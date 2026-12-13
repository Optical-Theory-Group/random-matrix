import functools
import os
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Self, Any, Callable, Generator
import tqdm
import numpy as np
import cupy as cp
import scipy
from pathos.pools import ProcessPool
import psutil
import multiprocessing as mp
import h5py
from pathlib import Path
import pickle

from random_matrix.input_statistics import (
    input_statistics_logger,
    medium_parameters,
    medium_statistics,
)
from random_matrix.modes import mode_grid
from random_matrix.utils import (
    array_utils,
    geometry_utils,
    integration_utils,
    special_functions,
    system_utils,
)
from random_matrix.utils.types import Numeric, MathematicalFunction

# Cell-integrated kernel datasets in the A-matrix file (see
# IntegrationTaskPreparer.cell_integrated_kernel)
CELL_KERNEL_KEYS = ("K_pp", "K_pm", "K_mp")

ALLOWED_INTEGRATION_METHODS = ["cubature", "midpoint", "lattice"]
ALLOWED_STATISTIC_TYPES = ["mean", "covariance", "pseudo_covariance"]
WAVE_BLOCKS = [
    "pp,pp",
    "pp,pe",
    "pp,ep",
    "pp,ee",
    "pe,pe",
    "pe,ep",
    "pe,ee",
    "ep,ep",
    "ep,ee",
    "ee,ee",
]
BLOCKS = [
    "t,t",
    "t,r",
    "t,t2",
    "t,r2",
    "r,r",
    "r,t2",
    "r,r2",
    "t2,t2",
    "t2,r2",
    "r2,r2",
]


@dataclass(slots=True)
class IntegrationResult:
    """General integration result container.

    Contains results from executing an IntegrationTask object.

    Attributes
    ----------
    statistic_type:
        String that tracks what type of statistic is being calculated.
        The options are "mean", "covariance" and "pseudo_covariance"
    block_location:
        Pair of strings that trick which block the integrated statistic is for
        Examples include ("pp", "t") or ("pppp", "tt")
    sub_block_locations:
        list describing how the task outputs map back to positions within the
        relevant block. The slice object is for accessing parts of the
        domain stack, while the tuple tracks the modes inolved in the
        statistical calculation.
    integral:
        The result of the task integration.
    """

    statistic_type: str
    block_location: tuple[str, str]
    sub_block_locations: list[tuple[int, int]]
    integral: Numeric

    def __post_init__(self) -> None:
        if self.statistic_type not in ALLOWED_STATISTIC_TYPES:
            raise ValueError(
                f"Invalid statistic type: {self.satistic_type}. "
                f"Pick from {ALLOWED_STATISTIC_TYPES}"
            )

    # def __str__(self) -> str:
    #     string = (
    #         f"Statistic type: {self.statistic_type}\n"
    #         f"Matrix block: {self.block_location}\n"
    #         f"Number of integrals: {len(self.integral)}"
    #     )

    #     return string


@dataclass(slots=True)
class IntegrationResultList:
    """Container class for holding many IntegrationResult objects."""

    results: list[IntegrationResult] = field(default_factory=list)

    # def __str__(self) -> str:
    #     string = f"Number of results: {len(self.results)}\n" f"Results key:\n"

    #     for i, result in enumerate(self.results):
    #         string += (
    #             f"{i}, {result.statistic_type}, "
    #             f"{len(result.integral)} integrals, "
    #             f"{result.block_location}\n"
    #         )

    #     return string

    def append_result(self, new_result: IntegrationResult) -> None:
        self.results.append(new_result)

    def merge_result_list(self, new_result_list: Self) -> None:
        """Append results from another result list object to itself"""

        self.results += new_result_list.results

    def by_statistic_type(self, statistic_type: str) -> Self:
        new_result_list = IntegrationResultList(
            [
                result
                for result in self.results
                if result.statistic_type == statistic_type
            ]
        )
        return new_result_list

    def get(
        self,
        statistic_type: str = "covariance",
        wave_block: str = "pp,pp",
        block: str = "t,t",
        sub_block: tuple[int, int, int, int] = (0, 0, 0, 0),
    ) -> IntegrationResult | None:
        """Get a statistic from the list based on desired properties"""
        for result in self.results:
            is_correct = (
                result.statistic_type == statistic_type
                and result.block_location == (wave_block, block)
                and sub_block in result.sub_block_locations
            )
            if is_correct:
                return result
        return None


@dataclass(slots=True, kw_only=True)
class IntegrationTask(ABC):
    """General integration task container.

    Consists of a function that is to be integrated over many different domains

    Attributes
    ----------
    integrand:
        The function to be integrated.
    domain_stack:
        A numpy array containing all of the integration domains.
    statistic_type:
        String that tracks what type of statistic is being calculated.
        The options are "mean", "covariance" and "pseudo_covariance"
    block_location:
        Pair of strings that trick which block the integrated statistic is for
        Examples include ("pp", "t") or ("pppp", "tt")
    sub_block_locations:
        list describing how the task outputs map back to positions within the
        relevant block. The slice object is for accessing parts of the
        domain stack, while the tuple tracks the modes inolved in the
        statistical calculation.
    const_factor:
        Additional constant factors that multiply all the integrals in the task
    """

    integrand: MathematicalFunction
    statistic_type: str
    block_location: tuple[str, str]
    sub_block_locations: list[tuple[slice, tuple[int, int]]]

    const_factor: Numeric = 1.0
    extra_factor: Numeric = 1.0
    use_cupy: bool = False

    @property
    def get_xp(self):
        return cp if self.use_cupy else np

    def __str__(self) -> str:
        string = (
            f"Statistic type: {self.statistic_type}\n"
            f"Matrix block: {self.block_location}\n"
            f"Number of integrals: {self.num_integrals()}"
        )

        return string

    def execute_task(self) -> IntegrationResult:
        """Perofrm the integral associated with the task."""
        xp = self.get_xp
        integral = self.compute_integral()

        # Results should be added over the slices. This corresponds to adding
        # integrals over the triangular subregions of the integration domain
        num_outputs, output_dim = xp.shape(integral)
        slices = [s[0] for s in self.sub_block_locations]
        locations = [s[1] for s in self.sub_block_locations]
        num_slices = len(slices)
        output = xp.zeros((num_slices, output_dim), dtype=xp.complex128)

        for i, s in enumerate(slices):
            partial_output = xp.sum(integral[s, :], axis=0)
            output[i, :] = partial_output

        return IntegrationResult(
            self.statistic_type,
            self.block_location,
            locations,
            self.const_factor * self.extra_factor * output,
        )

    @abstractmethod
    def compute_integral(self) -> Numeric:
        pass

    @abstractmethod
    def num_integrals(self) -> int:
        pass


@dataclass(slots=True, kw_only=True)
class MidpointIntegrationTask(IntegrationTask):
    midpoint_array: np.ndarray | None = None
    volume_array: np.ndarray | None = None
    is_eight_dimensions: bool = True

    def __post_init__(self):
        """Initialize arrays"""
        xp = self.get_xp
        if self.midpoint_array is None:
            num_dims = 8 if self.is_eight_dimensions else 6
            self.midpoint_array = xp.zeros((0, num_dims), dtype=xp.float64)
        if self.volume_array is None:
            self.volume_array = xp.zeros((0, 1), dtype=xp.float64)

    def compute_integral(self) -> Numeric:
        return integration_utils.midpoint_integral(
            self.integrand, self.midpoint_array, self.volume_array
        )

    def num_integrals(self) -> int:
        return len(self.midpoint_array)


@dataclass(slots=True)
class CubatureIntegrationTask(IntegrationTask):
    simplex_array: np.ndarray | None = None
    cubature_scheme: Any = None
    use_dirac_density: bool = False

    def __post_init__(self):
        """Validate simplex shape based on use_dirac_density flag"""
        xp = self.get_xp
        if self.statistic_type == "mean":
            expected_shape = (3, 2)
        else:
            expected_shape = (3, 2) if self.use_dirac_density else (7, 6)

        if self.simplex_array is None:
            num_vertices, num_dimensions = expected_shape
            self.simplex_array = xp.zeros(
                (0, *expected_shape), dtype=xp.float64
            )

        # Validate dimensionality
        if self.simplex_array.ndim != 3:
            raise ValueError(
                f"Expected simplex_array to have 3 dimensions (N, {expected_shape[0]}, {expected_shape[1]}), "
                f"but got shape {self.simplex_array.shape} with {self.simplex_array.ndim} dimensions."
            )

        num_simplices, num_vertices, num_dimensions = self.simplex_array.shape
        if (num_vertices, num_dimensions) != expected_shape:
            raise ValueError(
                f"Invalid simplex shape: expected each simplex to have shape {expected_shape} "
                f"(i.e., {expected_shape[0]} vertices in {expected_shape[1]}D), "
                f"but got ({num_vertices} vertices in {num_dimensions}D). "
                f"Full array shape is {self.simplex_array.shape}."
            )

    def compute_integral(self) -> Numeric:
        return integration_utils.simplex_integral(
            self.integrand, self.simplex_array, self.cubature_scheme
        )

    def num_integrals(self) -> int:
        return len(self.simplex_array)


@dataclass(slots=True)
class IntegrationTaskConfig:
    """Configuration metadata for controlling the degree of parallelisation of the
    integration tasks

    Attributes
    ----------
    integrals_per_task:
        A limit for how many integration domains should be allowed in each
        task. If None, there will be no limit.
    cpu_ram_limit:
        Maximum percentage that the CPU's RAM is allowed to reach before
        integration tasks will automatically be executed to free up space
    """

    integrals_per_task: int | None = 1
    ram_limit: float = 0
    use_gpu: bool = False
    covariance_cubature_scheme: Any | None = (None,)
    integration_method: str = "lattice"
    include_inter_block_correlations: bool = False

    def __post_init__(self):
        if self.integration_method not in ALLOWED_INTEGRATION_METHODS:
            raise ValueError(
                f"Invalid method: {self.integration_method}. Pick from "
                f"{ALLOWED_INTEGRATION_METHODS}"
            )


@dataclass(slots=True)
class IntegrationTaskList:
    """Container class for many IntegrationTask objects."""

    tasks: list[IntegrationTask] = field(default_factory=list)

    def __str__(self) -> str:
        string = f"Number of tasks: {len(self.tasks)}\n" f"Tasks key:\n"

        for i, task in enumerate(self.tasks):
            string += (
                f"{i}, {task.statistic_type}, "
                f"{task.num_integrals()} triangles, "
                f"{task.block_location}\n"
            )

        return string

    def append_task(self, new_task: IntegrationTask) -> None:
        """Add a new task to the task list"""

        self.tasks.append(new_task)

    def merge_task_list(self, new_task_list: Self) -> None:
        """Append tasks from another task list object to itself"""

        self.tasks += new_task_list.tasks

    def execute_tasks(self) -> IntegrationResultList:
        # Multiprocessing parameters
        num_tasks = len(self.tasks)

        num_processes = min(num_tasks, os.cpu_count())
        parallelised_function = functools.partial(
            self._execute_tasks_partial,
            progress_bar=tqdm.tqdm,
        )

        partial_tasks = array_utils.split_list(self.tasks, num_processes)

        with ProcessPool(processes=num_processes) as pool:
            out = pool.map(parallelised_function, partial_tasks)

        results_list = IntegrationResultList()
        for partial_result_list in out:
            for result in partial_result_list.results:
                results_list.append_result(result)

        return results_list

    @staticmethod
    def _execute_tasks_partial(tasks, progress_bar):
        results_list = IntegrationResultList()
        for task in progress_bar(tasks):
            new_result = task.execute_task()
            results_list.append_result(new_result)
        return results_list

    # def execute_tasks(self) -> IntegrationResultList:
    #     """Perofrm the integral associated with all tasks."""

    #     results_list = IntegrationResultList()
    #     for task in tqdm.tqdm(self.tasks):
    #         new_result = task.execute_task()
    #         results_list.append_result(new_result)
    #     return results_list


class IntegrationTaskPreparer:
    """
    power_conserving_volumes :
        Lattice (square) grids only. If True (default), the covariance of a
        mode-averaged element uses the volume w_i*w_j*sqrt(w_i*w_j) (= w^3 for
        interior modes) instead of the exact 6D cell-overlap volume. The
        overlap volume is only 4/9 of w^3 for square cells, so with it the
        sampled slab scatters ~44% of n*sigma_s*L and the coherent beam does
        not obey Beer-Lambert. Set to False to use the 6D volumes:
        IntegrationTaskPreparer.power_conserving_volumes = False
        Grids that are not lattices always use the 6D overlap volumes, as in
        the original library; this flag has no effect on them.
    """

    power_conserving_volumes: bool = True

    # Cell-integrated single-scattering kernel (equal-area radial grids).
    # The covariance of an element t_ij is proportional to |A|^2 / (k_iz k_jz)
    # times the cell area. Evaluating that at the cell centre is the midpoint
    # rule for d^2k / k_z = dOmega, whose 1/k_z singularity at |k_par| -> 1
    # makes the outermost ring capture far too little scattered power (and
    # less for p than for s); the error decays only as N_rings^(-1/2). With
    # this flag the autocorrelations use instead
    #   K_ij = 1/(a_i a_j) * int_cell_i dOmega int_cell_j dOmega' A A^dag,
    # integrated in (theta, phi) with Gauss points, where a is the cell's
    # k_par area. The cells then tile the hemisphere exactly and a layer
    # scatters the full sigma_sca for both polarisations.
    cell_integrated_kernel: bool = False
    cell_quadrature_points: tuple[int, int] = (6, 3)  # (theta, phi) per cell
    # Counterfactual test only (scratch copy). "physical": Mie kernel as is.
    # "symmetrised": for every pair of cells, p->p and s->s carry the same power
    # (their average), and so do p->s and s->p; correlation coefficients are kept.
    # "swapped": the powers of p and s are exchanged (p->p <-> s->s, p->s <-> s->p).
    # Both keep reciprocity and the total scattered power of every input.
    # "same_shape": each input polarisation keeps its own total power into the
    # block (= hemisphere: t forward, r backward) but both share the
    # polarisation-averaged angular distribution within it.
    # "same_hemisphere": each input polarisation keeps its own angular
    # distribution within the block, but both get the averaged block total.
    # These two scale by input polarisation only; the library derives the
    # reciprocal partner elements, so those carry the same factors on their
    # output polarisation (the matrices stay exactly reciprocal and unitary).
    kernel_polarisation: str = "physical"
    # Square (lattice) grids of whole cells, e.g. square_full805: the cells do
    # not reach |k_par| = 1. If True, the uncovered part of the unit disk is
    # given to the nearest cell (by centre), so each outer cell integrates over
    # its square plus the grazing directions just outside it and every input
    # captures the full sigma_sca. If False only the squares are integrated
    # (the missing band stays missing).
    cell_rim_absorb: bool = True
    # Square cells: sub-squares per side (each becomes one quadrature point with
    # its exact solid angle) and fine Gauss points per sub-square side.
    square_sub_cells: int = 3
    square_fine_points: int = 8

    def __init__(
        self,
        mode_grid: mode_grid.ModeGrid,
        medium_parameters: medium_parameters.MediumParameters,
        medium_statistics: medium_statistics.MediumStatistics,
        logger: input_statistics_logger.InputStatisticsLogger,
        integration_task_config: IntegrationTaskConfig = (
            IntegrationTaskConfig()
        ),
    ):
        self.integration_task_config = integration_task_config
        self.mode_grid = mode_grid
        self.medium_parameters = medium_parameters
        self.medium_statistics = medium_statistics
        self.logger = logger

    def _get_covariance_method_and_kwargs(
        self, indices: dict[str, dict[str, set[tuple[int, int]]]]
    ) -> tuple[Callable, dict]:
        """Choose the correct integration method based upon the config"""
        integration_method = self.integration_task_config.integration_method
        covariance_cubature_scheme = (
            self.integration_task_config.covariance_cubature_scheme
        )

        match integration_method:
            case "lattice":
                return self._get_covariance_results_lattice, {
                    "covariance_indices": indices["covariance"]
                }
            case "cubature" | "midpoint":
                return self._get_covariance_integration_results_parallelized, {
                    "integration_method": integration_method,
                    "covariance_indices": indices["covariance"],
                    "covariance_cubature_scheme": covariance_cubature_scheme,
                }

    def get_integration_results(
        self,
        indices: dict[str, dict[str, set[tuple[int, int]]]],
    ) -> IntegrationTaskList:
        """Get an integration result list consisting of all required
        statistics."""
        master_result_list = IntegrationResultList()

        # The mean is quick, so always use a cubature based method
        with self.logger.log("mean"):
            master_result_list.merge_result_list(
                self._get_mean_integration_results(indices["mean"])
            )

        # # The covariance method needs be to chosen appropriately for the type
        # # of simulation being performed
        # covariance_method, covariance_kwargs = (
        #     self._get_covariance_method_and_kwargs(indices)
        # )
        # with self.logger.log("covariance"):
        #     master_result_list.merge_result_list(
        #         covariance_method(**covariance_kwargs)
        #     )

        return master_result_list

    def show_report(self) -> None:
        self.logger.show_report()

    # -------------------------------------------------------------------------
    # Mean
    # -------------------------------------------------------------------------

    def _get_mean_integrand(
        self, wave_block: str, block: str
    ) -> MathematicalFunction:
        mean_a_matrix = self.medium_statistics.get_mean_a_matrix()
        k = self.medium_parameters.k
        L = self.medium_parameters.L

        # Sort out signs of k_iz and k_jz
        ki_z_factor = -1.0 if block in {"r2", "t2"} else 1.0
        kj_z_factor = -1.0 if block in {"r", "t2"} else 1.0
        sinc_factor = (
            special_functions.sinc
            if block in {"r", "r2"}
            else special_functions.identity
        )

        def mean_integrand(
            integration_domain: np.ndarray | cp.ndarray,
        ) -> np.ndarray | cp.ndarray:
            """The integrand should be of shape N x 2, where N is the number
            of points that need to be evaluated. The final dimension is
            k_x and k_y"""
            xp = cp.get_array_module(integration_domain)
            k_x, k_y = integration_domain.T

            ki_x = k_x
            ki_y = k_y
            kj_x = k_x
            kj_y = k_y

            partial = xp.sqrt(1.0 - k_x**2 - k_y**2)
            ki_z = ki_z_factor * partial
            kj_z = kj_z_factor * partial

            # SHOULD THIS BE NEGATIVE OR DO I NEED TO USE ABS???
            sec_factor = 1.0 / ki_z
            output = (
                mean_a_matrix(ki_x, ki_y, ki_z, kj_x, kj_y, kj_z)
                * sinc_factor(k * L * ki_z)[:, xp.newaxis]
                * sec_factor[:, xp.newaxis]
            )
            return output

        return mean_integrand

    def _get_mean_integration_results(
        self, mean_indices: dict[str, dict[str, tuple[int, int]]]
    ) -> IntegrationResultList:
        """Main method for computing mean results"""

        # Factor common to all mean integrals
        const_factor = self.medium_parameters.mean_const_factor
        main_result_list = IntegrationResultList()

        # Prepare the master index set, which contains all possible indices
        # for which a mean will need to be calculated
        master_index_set = set()
        for wave_block, d in mean_indices.items():
            for block, i in d.items():
                master_index_set.update(i)

        # Prepare task dictionary
        wave_blocks = ["pp", "pe", "ep", "ee"]
        blocks = ["t", "r", "t2", "r2"]
        task_dict = {}
        for wave_block in wave_blocks:
            task_dict[wave_block] = {}
            for block in blocks:

                block_location = (wave_block, block)
                integrand = self._get_mean_integrand(wave_block, block)

                task = build_integration_task(
                    integration_method="cubature",
                    integrand=integrand,
                    statistic_type="mean",
                    block_location=block_location,
                    sub_block_locations=[],
                    const_factor=const_factor,
                    use_cupy=False,
                    cubature_scheme=None,
                    use_dirac_density=False,
                )
                task_dict[wave_block][block] = task

        for indices in self.logger.progress_bar(master_index_set):
            # Get integration domain. We can do this at this stage because,
            # given that indices exists, it must exist in at least one of the
            # sets in master_index_set.
            index = indices[0]
            mode = self.mode_grid.by_index(index)
            delaunay = scipy.spatial.Delaunay(mode.vertices)
            new_triangles = mode.vertices[delaunay.simplices]

            for wave_block in wave_blocks:
                for block in blocks:
                    # Check if the mean needs to be calculated for this
                    # particular wave_block, block pair
                    if indices not in mean_indices.get(wave_block, {}).get(
                        block, set()
                    ):
                        continue

                    # Add domain to integral task
                    old_stack_length = len(
                        task_dict[wave_block][block].simplex_array
                    )
                    new_stack_length = old_stack_length + len(new_triangles)
                    new_slice = slice(old_stack_length, new_stack_length)
                    new_indices = indices
                    new_sub_block_location = (new_slice, new_indices)
                    task_dict[wave_block][block].sub_block_locations.append(
                        new_sub_block_location
                    )

                    # Add new triangles to stack
                    task_dict[wave_block][block].simplex_array = np.vstack(
                        (
                            task_dict[wave_block][block].simplex_array,
                            new_triangles,
                        )
                    )

                    # Execute tasks if RAM usage is getting too high.
                    # Re-initialize relevant integration task
                    current_cpu_ram_usage = psutil.virtual_memory().percent
                    if (
                        current_cpu_ram_usage
                        > self.integration_task_config.ram_limit
                    ):
                        new_result = task_dict[wave_block][
                            block
                        ].execute_task()
                        main_result_list.append_result(new_result)

                        block_location = (wave_block, block)
                        integrand = self._get_mean_integrand(wave_block, block)

                        task = build_integration_task(
                            integration_method="cubature",
                            integrand=integrand,
                            statistic_type="mean",
                            block_location=block_location,
                            sub_block_locations=[],
                            const_factor=const_factor,
                            use_cupy=False,
                            cubature_scheme=None,
                            use_dirac_density=False,
                        )
                        task_dict[wave_block][block] = task

        # The tasks have all been prepared. Now execute them!
        for wave_block in wave_blocks:
            for block in blocks:
                new_result = task_dict[wave_block][block].execute_task()
                main_result_list.append_result(new_result)

        return main_result_list

    # -------------------------------------------------------------------------
    # Covariance
    # -------------------------------------------------------------------------

    def calculate_a_matrix_values(self, path: Path) -> None:
        """Pre-compute A matrix values for faster computation of statistics
        later on"""
        num_modes = self.mode_grid.num_propagating
        mean_mode_vertices_dict = (
            self.mode_grid.propagating_modes_mean_vertices_dict
        )
        mean_mode_vertices_array = np.stack(
            list(mean_mode_vertices_dict.values())
        )
        ki_array = np.repeat(mean_mode_vertices_array, num_modes, axis=0)
        ki_x_array, ki_y_array = ki_array[:, 0], ki_array[:, 1]
        ki_z_array = np.sqrt(1.0 - ki_x_array**2 - ki_y_array**2)
        kj_array = np.tile(mean_mode_vertices_array, (num_modes, 1))
        kj_x_array, kj_y_array = kj_array[:, 0], kj_array[:, 1]
        kj_z_array = np.sqrt(1.0 - kj_x_array**2 - kj_y_array**2)

        # A matrix values. p and m refere to positive or negative signs on
        # k_z
        get_A = self.medium_statistics.get_mean_a_matrix()
        A_matrix_values_pp = get_A(
            ki_x_array,
            ki_y_array,
            ki_z_array,
            kj_x_array,
            kj_y_array,
            kj_z_array,
        )
        A_matrix_values_pm = get_A(
            ki_x_array,
            ki_y_array,
            ki_z_array,
            kj_x_array,
            kj_y_array,
            -kj_z_array,
        )
        A_matrix_values_mp = get_A(
            ki_x_array,
            ki_y_array,
            -ki_z_array,
            kj_x_array,
            kj_y_array,
            kj_z_array,
        )
        A_matrix_values_mm = get_A(
            ki_x_array,
            ki_y_array,
            -ki_z_array,
            kj_x_array,
            kj_y_array,
            -kj_z_array,
        )
        with h5py.File(path, "w") as f:
            f.create_dataset("A_pp", data=A_matrix_values_pp)
            f.create_dataset("A_pm", data=A_matrix_values_pm)
            f.create_dataset("A_mp", data=A_matrix_values_mp)
            f.create_dataset("A_mm", data=A_matrix_values_mm)
            f.create_dataset("ki_x", data=ki_x_array)
            f.create_dataset("ki_y", data=ki_y_array)
            f.create_dataset("ki_z", data=ki_z_array)
            f.create_dataset("kj_x", data=kj_x_array)
            f.create_dataset("kj_y", data=kj_y_array)
            f.create_dataset("kj_z", data=kj_z_array)

        if self.cell_integrated_kernel:
            self._write_cell_integrated_kernel(path, get_A)

    def _cell_quadrature(self) -> list[tuple[np.ndarray, np.ndarray, float]]:
        """Gauss directions, solid-angle weights and k_par area of each cell.

        Each cell of an equal-area radial grid is treated as the annular
        sector r_in <= |k_par| <= r_out, phi_1 <= phi <= phi_2 read off its
        vertices. Integrating in (theta, phi), d^2k_par / k_z = dOmega =
        sin(theta) dtheta dphi is smooth, so the rim needs no special care.
        Cells are returned in the order of propagating_modes_mean_vertices_dict
        (the order used for the A matrix values).
        """
        n_theta, n_phi = self.cell_quadrature_points
        x_t, w_t = np.polynomial.legendre.leggauss(n_theta)
        x_p, w_p = np.polynomial.legendre.leggauss(n_phi)
        centres = self.mode_grid.propagating_modes_mean_vertices_dict
        vertices = self.mode_grid.propagating_modes_vertices_dict
        if self._is_square_grid():
            return self._square_cell_quadrature()
        cells = []
        for index, centre in centres.items():
            v = np.asarray(vertices[index])[:, :2]
            r = np.hypot(v[:, 0], v[:, 1])
            r_in, r_out = r.min(), min(r.max(), 1.0)
            # Azimuths of the non-origin vertices relative to the centre
            on_arc = v[r > 1e-12]
            phi_c = np.arctan2(centre[1], centre[0])
            d_phi = np.angle(
                np.exp(1j * (np.arctan2(on_arc[:, 1], on_arc[:, 0]) - phi_c))
            )
            phi_1, phi_2 = phi_c + d_phi.min(), phi_c + d_phi.max()
            t_1, t_2 = np.arcsin(r_in), np.arcsin(r_out)
            theta = (t_2 - t_1) / 2 * x_t + (t_2 + t_1) / 2
            phi = (phi_2 - phi_1) / 2 * x_p + (phi_2 + phi_1) / 2
            weights = np.outer(
                w_t * (t_2 - t_1) / 2 * np.sin(theta), w_p * (phi_2 - phi_1) / 2
            ).ravel()
            T, P = np.meshgrid(theta, phi, indexing="ij")
            T, P = T.ravel(), P.ravel()
            directions = np.column_stack(
                (np.sin(T) * np.cos(P), np.sin(T) * np.sin(P), np.cos(T))
            )
            area = (r_out**2 - r_in**2) / 2 * (phi_2 - phi_1)
            cells.append((directions, weights, area))

        solid_angle = sum(w.sum() for _, w, _ in cells)
        if not np.isclose(solid_angle, 2 * np.pi, rtol=1e-3):
            raise ValueError(
                f"Cells cover a solid angle {solid_angle:.5f}, not 2 pi; the "
                "cell-integrated kernel needs an equal-area radial grid."
            )
        return cells

    def _is_square_grid(self) -> bool:
        """True if every cell is the same axis-aligned square (whole cells only)."""
        vertices = self.mode_grid.propagating_modes_vertices_dict
        sides = set()
        for v in vertices.values():
            v = np.asarray(v)[:, :2]
            if len(v) != 4:
                return False
            dx, dy = np.ptp(v[:, 0]), np.ptp(v[:, 1])
            if not np.isclose(dx, dy, rtol=1e-9):
                return False
            sides.add(round(dx, 12))
        return len(sides) == 1

    def _square_cell_quadrature(self) -> list[tuple[np.ndarray, np.ndarray, float]]:
        """Quadrature for a grid of equal whole squares (k_par cells).

        Each square is split into square_sub_cells^2 sub-squares. Each one is
        integrated with square_fine_points^2 Gauss points in k_par, weight
        d^2k / k_z = dOmega, and replaced by a single point: its exact solid
        angle and the weight-averaged direction. The 1/k_z growth near the rim
        thus goes into the weights, and only the smooth A A^dag is
        approximated by its value at the point.

        With cell_rim_absorb the uncovered part of the unit disk (|k_par| up
        to 1) is sampled on a fine (theta, phi) grid, where dOmega is smooth.
        Each sample goes to the nearest cell centre and the samples are
        compressed per cell into a 3 x 3 (theta, phi) set of points in the
        same way. The uncovered solid angle is then rescaled so that the total
        is exactly 2 pi (it only absorbs the staircase sampling error).
        """
        centres = self.mode_grid.propagating_modes_mean_vertices_dict
        vertices = self.mode_grid.propagating_modes_vertices_dict
        index_list = list(centres)
        c = np.array([np.asarray(centres[i])[:2] for i in index_list])
        side = np.ptp(np.asarray(vertices[index_list[0]])[:, 0])
        area = side**2
        n_sub, n_fine = self.square_sub_cells, self.square_fine_points
        x_f, w_f = np.polynomial.legendre.leggauss(n_fine)

        def compress(directions, weights, labels):
            """One point per label: summed weight, weight-averaged unit direction."""
            out_k, out_w = [], []
            for lab in np.unique(labels):
                sel = labels == lab
                w = weights[sel]
                k = (directions[sel] * w[:, None]).sum(0)
                out_k.append(k / np.linalg.norm(k))
                out_w.append(w.sum())
            return np.array(out_k), np.array(out_w)

        # --- the squares: fine Gauss per sub-square, compressed to one point each
        h = side / n_sub
        u = (np.arange(n_sub) + 0.5) * h - side / 2            # sub-square centres
        fx = np.repeat(x_f * h / 2, n_fine)
        fy = np.tile(x_f * h / 2, n_fine)
        fw = np.outer(w_f, w_f).ravel() * (h / 2) ** 2
        sub_x = np.repeat(u, n_sub)
        sub_y = np.tile(u, n_sub)
        dx = (sub_x[:, None] + fx[None, :]).ravel()            # offsets from the centre
        dy = (sub_y[:, None] + fy[None, :]).ravel()
        dw = np.tile(fw, n_sub * n_sub)
        dlab = np.repeat(np.arange(n_sub * n_sub), len(fw))
        cells = []
        for cx, cy in c:
            kx, ky = cx + dx, cy + dy
            kz = np.sqrt(1 - kx**2 - ky**2)
            k3 = np.column_stack((kx, ky, kz))
            k_pts, w_pts = compress(k3, dw / kz, dlab)
            cells.append([k_pts, w_pts])
        covered = sum(w.sum() for _, w in cells)
        self._rim_absorb_report = dict(covered=covered)

        if self.cell_rim_absorb:
            key = {tuple(np.round(p / side).astype(int)) for p in c}
            boundary = np.array([
                any((n[0] + a, n[1] + b) not in key
                    for a in (-1, 0, 1) for b in (-1, 0, 1))
                for n in (tuple(np.round(p / side).astype(int)) for p in c)
            ])
            # innermost uncovered radius: inner corner of the boundary cells
            r0 = np.hypot(np.maximum(np.abs(c[boundary, 0]) - side / 2, 0),
                          np.maximum(np.abs(c[boundary, 1]) - side / 2, 0)).min()
            t0 = np.arcsin(min(r0, 1.0))
            n_t, n_p = 96, 8192
            x_t2, w_t2 = np.polynomial.legendre.leggauss(n_t)
            theta = (np.pi / 2 - t0) / 2 * x_t2 + (np.pi / 2 + t0) / 2
            w_theta = (np.pi / 2 - t0) / 2 * w_t2 * np.sin(theta)
            phi = (np.arange(n_p) + 0.5) * 2 * np.pi / n_p
            T, P = np.meshgrid(theta, phi, indexing="ij")
            T, P = T.ravel(), P.ravel()
            W = np.outer(w_theta, np.full(n_p, 2 * np.pi / n_p)).ravel()
            kx, ky, kz = np.sin(T) * np.cos(P), np.sin(T) * np.sin(P), np.cos(T)
            idx = np.column_stack((np.round(kx / side), np.round(ky / side))).astype(int)
            uncovered = np.array([tuple(n) not in key for n in idx])
            kx, ky, kz, W = kx[uncovered], ky[uncovered], kz[uncovered], W[uncovered]
            Tu, Pu = T[uncovered], P[uncovered]
            # nearest boundary-cell centre
            bc = np.where(boundary)[0]
            owner = np.empty(len(kx), dtype=int)
            for s in range(0, len(kx), 100000):
                d2 = ((kx[s:s + 100000, None] - c[bc, 0]) ** 2
                      + (ky[s:s + 100000, None] - c[bc, 1]) ** 2)
                owner[s:s + 100000] = bc[np.argmin(d2, axis=1)]
            scale = (2 * np.pi - covered) / W.sum()
            self._rim_absorb_report.update(
                uncovered_sampled=W.sum(), scale=scale,
                cells_absorbing=len(np.unique(owner)))
            W = W * scale
            k3 = np.column_stack((kx, ky, kz))
            for cell in np.unique(owner):
                sel = owner == cell
                t_c, p_c = Tu[sel], Pu[sel]
                # 3 x 3 bins in theta and in phi (phi relative to the cell centre)
                p_rel = np.angle(np.exp(1j * (p_c - np.arctan2(c[cell, 1], c[cell, 0]))))
                tb = np.minimum((3 * (t_c - t_c.min()) / (np.ptp(t_c) + 1e-15)).astype(int), 2)
                pb = np.minimum((3 * (p_rel - p_rel.min()) / (np.ptp(p_rel) + 1e-15)).astype(int), 2)
                k_pts, w_pts = compress(k3[sel], W[sel], 3 * tb + pb)
                cells[cell][0] = np.vstack((cells[cell][0], k_pts))
                cells[cell][1] = np.concatenate((cells[cell][1], w_pts))
            solid_angle = sum(w.sum() for _, w in cells)
            if not np.isclose(solid_angle, 2 * np.pi, rtol=1e-9):
                raise ValueError(f"square quadrature covers {solid_angle}, not 2 pi")
        return [(k, w, area) for k, w in cells]

    def missing_cell_kernels(self, path: Path) -> list[str]:
        """K_* datasets that cell_integrated_kernel needs but path lacks.

        Empty when the flag is off. Lets a cached A-matrix file written
        without the flag (or by an interrupted run) be completed instead of
        silently falling back to the centre-point kernel."""
        if not self.cell_integrated_kernel:
            return []
        with h5py.File(path, "r") as f:
            return [name for name in CELL_KERNEL_KEYS if name not in f]

    def add_cell_integrated_kernel(self, path: Path) -> None:
        """Write the missing K_* datasets into an existing A-matrix file."""
        self._write_cell_integrated_kernel(
            path, self.medium_statistics.get_mean_a_matrix()
        )

    def _write_cell_integrated_kernel(self, path: Path, get_A: Callable) -> None:
        """Store K_pp, K_pm, K_mp: cell-averaged A A^dag for every (i, j).

        Datasets already present in path are kept, so an interrupted run
        resumes where it stopped."""
        with h5py.File(path, "r") as f:
            existing = set(f.keys())
        cells = self._cell_quadrature()
        num_modes = len(cells)
        k_all = np.concatenate([k for k, _, _ in cells])
        w_all = np.concatenate([w for _, w, _ in cells])
        areas = np.array([a for _, _, a in cells])
        starts = np.cumsum([0] + [len(w) for _, w, _ in cells[:-1]])

        # (sign of k_z on the input side, sign on the output side), as A_pp etc.
        for name, s_in, s_out in [("K_pp", 1, 1), ("K_pm", 1, -1), ("K_mp", -1, 1)]:
            if name in existing:
                continue
            kernel = np.empty((num_modes * num_modes, 16), dtype=complex)
            for i, (k_i, w_i, a_i) in enumerate(
                self.logger.progress_bar(cells)
            ):
                k_in = np.repeat(k_i, len(w_all), axis=0)
                k_out = np.tile(k_all, (len(w_i), 1))
                A = get_A(
                    k_in[:, 0], k_in[:, 1], s_in * k_in[:, 2],
                    k_out[:, 0], k_out[:, 1], s_out * k_out[:, 2],
                ).reshape(len(w_i), len(w_all), 4)
                A = A * np.sqrt(np.outer(w_i, w_all))[..., np.newaxis]
                # sum over input points: (output points, 4, 4) -> (.., 16)
                outer = np.einsum("pna,pnb->nab", A, A.conj()).reshape(-1, 16)
                per_cell = np.add.reduceat(outer, starts, axis=0)
                kernel[i * num_modes : (i + 1) * num_modes] = per_cell / (
                    a_i * areas[:, np.newaxis]
                )
            kernel = self._polarisation_counterfactual(kernel)
            with h5py.File(path, "a") as f:
                f.create_dataset(name, data=kernel)

    def _polarisation_counterfactual(self, kernel: np.ndarray) -> np.ndarray:
        """Apply kernel_polarisation to a (pairs, 16) kernel.

        The 16 entries are the 4x4 covariance of vec(A), with A a 2x2 matrix
        (rows: output theta/p, phi/s; columns: input p, s), vec index
        k = 2 * output + input. Diagonal entries 0, 5, 10, 15 are the powers
        p<-p, p<-s, s<-p, s<-s. New powers P' are imposed by K' = D K D with
        D = diag(sqrt(P'/P)), which keeps every correlation coefficient and
        keeps K' positive semi-definite.
        """
        mode = self.kernel_polarisation
        if mode == "physical":
            return kernel
        if mode in ("same_shape", "same_hemisphere"):
            return self._input_polarisation_counterfactual(kernel, mode)
        P = kernel[:, [0, 5, 10, 15]].real                 # pp, p<-s, s<-p, ss
        if mode == "symmetrised":
            co, cross = (P[:, 0] + P[:, 3]) / 2, (P[:, 1] + P[:, 2]) / 2
            new = np.stack([co, cross, cross, co], axis=1)
        elif mode == "swapped":
            new = P[:, [3, 2, 1, 0]]
        else:
            raise ValueError(f"unknown kernel_polarisation {mode!r}")
        D = np.sqrt(np.divide(new, P, out=np.zeros_like(P), where=P > 0))
        K = kernel.reshape(-1, 4, 4) * D[:, :, None] * D[:, None, :]
        return K.reshape(-1, 16)

    def _input_polarisation_counterfactual(self, kernel: np.ndarray, mode: str) -> np.ndarray:
        """Rescale the power leaving each input polarisation (see kernel_polarisation).

        Rows of kernel are ordered (input mode i) * num_modes + (output mode j).
        T_a(j) = power from input polarisation a into cell j (summed over output
        polarisations); H_a = sum_j T_a(j) is its total into this block and
        S_a(j) = T_a(j) / H_a its angular shape. vec index k = 2 * b + a, so the
        factor f_a(j) multiplies the entries with input polarisation a through
        K' = D K D, D_k = sqrt(f_a): correlation coefficients are unchanged.
        """
        n = self.mode_grid.num_propagating
        K = kernel.reshape(n, n, 4, 4)
        diag = np.einsum("ijkk->ijk", K).real                  # (i, j, k)
        T = np.stack([diag[..., 0] + diag[..., 2],             # input p: p<-p + s<-p
                      diag[..., 1] + diag[..., 3]], axis=-1)   # input s: p<-s + s<-s
        H = T.sum(axis=1, keepdims=True)                       # (i, 1, a)
        if mode == "same_shape":
            shape = (T / H).mean(axis=-1, keepdims=True)       # averaged shape
            target = H * shape
        else:                                                  # same_hemisphere
            target = T / H * H.mean(axis=-1, keepdims=True)
        f = np.divide(target, T, out=np.ones_like(T), where=T > 0)   # (i, j, a)
        D = np.sqrt(f[..., [0, 1, 0, 1]])                      # k = 2b + a -> a = k % 2
        K = K * D[..., :, None] * D[..., None, :]
        return K.reshape(-1, 16)

    def calculate_volumes_lattice(self, path: Path) -> None:
        """Pre-compute volumes for faster computation of statistics
        later on"""
        is_edge_dict = self.mode_grid.propagating_modes_is_edge_dict
        mode_vertices_dict = self.mode_grid.propagating_modes_vertices_dict

        # Calculate the central volume that is re-used a lot
        central_mode_vertices = mode_vertices_dict[0]
        central_volume = (
            geometry_utils.get_six_dimensional_intersection_volume(
                central_mode_vertices,
                central_mode_vertices,
                central_mode_vertices,
                central_mode_vertices,
            )
        )
        volumes = {(0, 0): central_volume}

        for count, first in enumerate(
            self.logger.progress_bar(self.mode_grid.propagating_indices)
        ):
            for second in self.mode_grid.propagating_indices[count:]:
                # Most cases are equal to the central weight. We don't
                # need to do anything for these cases
                if not (is_edge_dict[first] or is_edge_dict[second]):
                    volumes[(first, second)] = central_volume
                    continue

                # At least one of i and j is an edge mode
                mode_i_vertices = mode_vertices_dict[first]
                mode_j_vertices = mode_vertices_dict[second]
                volume = (
                    geometry_utils.get_six_dimensional_intersection_volume(
                        mode_i_vertices,
                        mode_j_vertices,
                        mode_i_vertices,
                        mode_j_vertices,
                    )
                )
                volumes[(first, second)] = volume

        with open(path, "wb") as f:
            pickle.dump(volumes, f)

    def calculate_volumes(self, path: Path) -> None:
        """Pre-compute volumes for faster computation of statistics
        later on"""
        mode_vertices_dict = self.mode_grid.propagating_modes_vertices_dict

        volumes = {}

        for count, first in enumerate(
            self.logger.progress_bar(self.mode_grid.propagating_indices)
        ):
            for second in self.mode_grid.propagating_indices[count:]:
                mode_i_vertices = mode_vertices_dict[first]
                mode_j_vertices = mode_vertices_dict[second]
                volume = (
                    geometry_utils.get_six_dimensional_intersection_volume(
                        mode_i_vertices,
                        mode_j_vertices,
                        mode_i_vertices,
                        mode_j_vertices,
                    )
                )
                volumes[(first, second)] = volume

        with open(path, "wb") as f:
            pickle.dump(volumes, f)

    def get_covariance_results_lattice_generator(
        self,
        indices: list[tuple[int, int, int, int]],
        mode_indices: list[int],
        block_key: str,
        a_matrix_values_path: Path,
        volumes_path: Path,
    ) -> Generator:
        """Get all the covariance results for lattice based mode_grids
        where memory effect is desired. This uses several appoximations to
        make the computation time faesible."""

        k = self.medium_parameters.k
        L = self.medium_parameters.L
        const_factor = self.medium_parameters.cov_const_factor
        num_modes = self.mode_grid.num_propagating
        weights_dict = self.mode_grid.propagating_modes_weights_dict

        # Load appropriate pre-computed A matrix values
        a_matrix_values_key_map = {"t": "A_pp", "r": "A_pm", "r2": "A_mp"}
        kernel_key = {"t": "K_pp", "r": "K_pm", "r2": "K_mp"}[block_key]
        # The stored ki_z, kj_z are unsigned. The depth phase needs the signed
        # k_z of the block (as in the mean integrand): in reflection the two
        # k_z add, in transmission they subtract.
        s_i = -1.0 if block_key in {"r2", "t2"} else 1.0
        s_j = -1.0 if block_key in {"r", "t2"} else 1.0
        with h5py.File(a_matrix_values_path, "r") as f:
            A_matrix_values = f[a_matrix_values_key_map[block_key]][:]
            ki_z_array = f["ki_z"][:]
            kj_z_array = f["kj_z"][:]
            # Cell-integrated kernel, if it was computed (see class docstring)
            cell_kernel = f[kernel_key][:] if kernel_key in f else None

        # Load the weights
        with open(volumes_path, "rb") as f:
            volumes = pickle.load(f)

        # Power-conserving normalisation (see class docstring), lattice grids
        # only. For an interior cell the overlap volume is a fixed fraction of
        # w^3 (4/9 for squares); cross-correlations are rescaled by the same
        # factor so correlation coefficients are unchanged. Other grids use
        # the 6D overlap volumes from calculate_volumes.
        power_conserving = (
            self.power_conserving_volumes and self.mode_grid.is_lattice
        )
        if power_conserving and (0, 0) in volumes:
            central_weight = weights_dict[self.mode_grid.central_index]
            interior_volume_scale = central_weight**3 / volumes[(0, 0)]
        else:
            interior_volume_scale = None

        # Begin main quadruple index loop
        reciprocity_correction = int((num_modes - 1) // 2)
        for indices in self.logger.progress_bar(indices):
            i, j, u, v = indices
            i_sequence = mode_indices.index(i)
            j_sequence = mode_indices.index(j)
            u_sequence = mode_indices.index(u)
            v_sequence = mode_indices.index(v)
            # Determine domain volume. If it's an auto-correlation, it might
            # be an edge mode, which will have smaller area.
            if power_conserving:
                if i == u and j == v:
                    wi_, wj_ = weights_dict[i], weights_dict[j]
                    volume = wi_ * wj_ * np.sqrt(wi_ * wj_)
                elif interior_volume_scale is None:
                    raise ValueError(
                        "Cross-correlations need a lattice grid with a "
                        "central mode; this grid has none."
                    )
                else:
                    volume = volumes[(0, 0)] * interior_volume_scale
            elif i == u and j == v:
                volume = volumes.get((i, j)) or volumes.get((j, i))
            else:
                volume = volumes[(0, 0)]

            # Calculate integral
            ij_val = num_modes * i_sequence + j_sequence
            uv_val = num_modes * u_sequence + v_sequence
            ki_z = ki_z_array[ij_val]
            kj_z = kj_z_array[ij_val]
            ku_z = ki_z_array[uv_val]
            kv_z = kj_z_array[uv_val]
            wi = weights_dict[i]
            wj = weights_dict[j]
            wu = weights_dict[u]
            wv = weights_dict[v]
            sec_factor = 1.0 / np.sqrt(np.abs(ki_z * kj_z * ku_z * kv_z))
            weight_factor = 1.0 / np.sqrt(wi * wj * wu * wv)
            A_ij = A_matrix_values[ij_val]
            A_uv = A_matrix_values[uv_val]
            # Depth average over -L/2 < z < L/2 gives L * sinc(k L dQ_z / 2):
            # the 1/2 makes the covariance describe a slab of thickness L,
            # like the mean and the prefactor n L / k^2 (it was missing).
            # dQ_z uses the signed k_z of the block (r, r2: k_iz + k_jz).
            dQ_z = (s_i * ki_z - s_j * kj_z) - (s_i * ku_z - s_j * kv_z)
            sinc_factor = special_functions.sinc(0.5 * k * L * dQ_z)
            if cell_kernel is not None and i == u and j == v:
                # Cell average of A A^dag / (k_z k_z'); sinc = 1 here
                kernel = cell_kernel[ij_val]
            else:
                kernel = sec_factor * np.outer(A_ij, A_uv.conj()).ravel()
            covariance = (
                volume
                * const_factor
                * sinc_factor
                * weight_factor
                * kernel
            )[np.newaxis, :]
            new_result = IntegrationResult(
                "covariance",
                ("pp,pp", f"{block_key},{block_key}"),
                [(i, j, u, v)],
                covariance,
            )
            yield new_result

    # def _get_covariance_integrand(
    #     self,
    #     wave_block_one: str,
    #     wave_block_two: str,
    #     block_one: str,
    #     block_two: str,
    #     is_eight_dimensions: bool = False,
    #     is_pseudo_covariance: bool = False,
    # ) -> MathematicalFunction:
    #     """Get the integrand for covariance calculations. Note that this does
    #     not include mode weights. We choose to add those in at the end."""

    #     covariance_a_matrix = (
    #         self.medium_statistics.get_covariance_a_matrix()
    #         if not is_pseudo_covariance
    #         else self.medium_statistics.get_pseudo_covariance_a_matrix()
    #     )
    #     k = self.medium_parameters.k
    #     L = self.medium_parameters.L

    #     ki_z_factor = -1.0 if block_one in {"r2", "t2"} else 1.0
    #     kj_z_factor = -1.0 if block_one in {"r", "t2"} else 1.0
    #     ku_z_factor = -1.0 if block_two in {"r2", "t2"} else 1.0
    #     kv_z_factor = -1.0 if block_two in {"r", "t2"} else 1.0
    #     pseudo_sign = -1.0 if is_pseudo_covariance else 1.0

    #     def covariance_integrand(
    #         integration_domain: np.ndarray | cp.ndarray,
    #     ) -> np.ndarray | cp.ndarray:
    #         """The integrand should be of shape N x 6, where N is the number
    #         of points that need to be evaluated. The final dimension is
    #         ki_x, ki_y, kj_x, kj_y, ku_x, ku_y"""
    #         xp = cp.get_array_module(integration_domain)

    #         # Work out wavevectors
    #         if is_eight_dimensions:
    #             ki_x, ki_y, kj_x, kj_y, ku_x, ku_y, kv_x, kv_y = (
    #                 integration_domain.T
    #             )
    #         else:
    #             ki_x, ki_y, kj_x, kj_y, ku_x, ku_y = integration_domain.T
    #             kv_x = pseudo_sign * (-ki_x + kj_x) + ku_x
    #             kv_y = pseudo_sign * (-ki_y + kj_y) + ku_y
    #         ki_z = ki_z_factor * xp.sqrt(1.0 - ki_x**2 - ki_y**2)
    #         kj_z = kj_z_factor * xp.sqrt(1.0 - kj_x**2 - kj_y**2)
    #         ku_z = ku_z_factor * xp.sqrt(1.0 - ku_x**2 - ku_y**2)
    #         kv_z = kv_z_factor * xp.sqrt(1.0 - kv_x**2 - kv_y**2)

    #         sinc_factor = special_functions.sinc(
    #             k * L * (ki_z - kj_z - pseudo_sign * (ku_z - kv_z))
    #         )
    #         sec_factor = 1.0 / xp.sqrt(xp.abs(ki_z * kj_z * ku_z * kv_z))

    #         output = (
    #             covariance_a_matrix(
    #                 ki_x,
    #                 ki_y,
    #                 ki_z,
    #                 kj_x,
    #                 kj_y,
    #                 kj_z,
    #                 ku_x,
    #                 ku_y,
    #                 ku_z,
    #                 kv_x,
    #                 kv_y,
    #                 kv_z,
    #             )
    #             * sinc_factor[:, xp.newaxis]
    #             * sec_factor[:, xp.newaxis]
    #         )

    #         return output

    #     return covariance_integrand

    # def get_covariance_results_generator(
    #     self,
    #     indices: list[tuple[int, int, int, int]],
    #     block_key: str,
    #     volumes_path: Path,
    #     integration_task_config,
    #     integration_method: str = "midpoint",
    #     covariance_cubature_scheme: Any | None = None,
    #     is_eight_dimensions: bool = True,
    # ) -> Generator:
    #     xp = cp if integration_task_config.use_gpu else np

    #     # Factor common to all covariance integrals
    #     const_factor = self.medium_parameters.cov_const_factor

    #     # Load the weights
    #     with open(volumes_path, "rb") as f:
    #         volumes = pickle.load(f)

    #     # Prepare task dictionaries
    #     covariance_task_dict = {}
    #     pseudo_covariance_task_dict = {}

    #     for wave_block in WAVE_BLOCKS:
    #         wave_block_one, wave_block_two = wave_block.split(",")

    #         covariance_task_dict[wave_block] = {}
    #         pseudo_covariance_task_dict[wave_block] = {}

    #         for block in BLOCKS:
    #             block_one, block_two = block.split(",")
    #             block_location = (wave_block, block)

    #             # Set up covariance and pseudo_covariance tasks separately
    #             covariance_integrand = get_covariance_integrand(
    #                 medium_statistics,
    #                 medium_parameters,
    #                 wave_block_one,
    #                 wave_block_two,
    #                 block_one,
    #                 block_two,
    #                 is_eight_dimensions,
    #                 is_pseudo_covariance=False,
    #             )
    #             covariance_task = build_integration_task(
    #                 integration_method=integration_method,
    #                 integrand=covariance_integrand,
    #                 statistic_type="covariance",
    #                 block_location=block_location,
    #                 sub_block_locations=[],
    #                 const_factor=const_factor,
    #                 use_cupy=integration_task_config.use_gpu,
    #                 cubature_scheme=covariance_cubature_scheme,
    #                 use_dirac_density=False,
    #                 is_eight_dimensions=is_eight_dimensions,
    #             )
    #             covariance_task_dict[wave_block][block] = covariance_task

    #             # Pseudo_covariance
    #             pseudo_covariance_integrand = get_covariance_integrand(
    #                 medium_statistics,
    #                 medium_parameters,
    #                 wave_block_one,
    #                 wave_block_two,
    #                 block_one,
    #                 block_two,
    #                 is_eight_dimensions,
    #                 is_pseudo_covariance=True,
    #             )
    #             pseudo_covariance_task = build_integration_task(
    #                 integration_method=integration_method,
    #                 integrand=pseudo_covariance_integrand,
    #                 statistic_type="pseudo_covariance",
    #                 block_location=block_location,
    #                 sub_block_locations=[],
    #                 const_factor=const_factor,
    #                 use_cupy=integration_task_config.use_gpu,
    #                 cubature_scheme=covariance_cubature_scheme,
    #                 use_dirac_density=False,
    #                 is_eight_dimensions=is_eight_dimensions,
    #             )
    #             pseudo_covariance_task_dict[wave_block][
    #                 block
    #             ] = pseudo_covariance_task

    #     # Main loop
    #     mode_vertices_dict = mode_grid.propagating_modes_vertices_dict
    #     mean_mode_vertices_dict = (
    #         mode_grid.propagating_modes_mean_vertices_dict
    #     )

    #     # Work out the volume common to the majority of the memory effect
    #     # type correlations
    #     repeating_mode_vertices = mode_vertices_dict.get(0)
    #     cartesian_product = geometry_utils.iterated_cartesian_product(
    #         [
    #             repeating_mode_vertices,
    #             repeating_mode_vertices,
    #             repeating_mode_vertices,
    #             repeating_mode_vertices,
    #         ]
    #     )
    #     reduced_intersection = geometry_utils.get_intersection_vertices(
    #         cartesian_product
    #     )[:, columns_to_keep]
    #     reduced_hull = scipy.spatial.ConvexHull(
    #         reduced_intersection, qhull_options="QJ"
    #     )
    #     repeating_volume = reduced_hull.volume
    #     my_counter = 0
    #     for indices in logger.progress_bar(master_indices):
    #         my_counter += 1
    #         # Work out the template's integration domain
    #         # This involves the higher dimensional geometry
    #         i, j, u, v = indices

    #         centroid = np.concatenate(
    #             [
    #                 mean_mode_vertices_dict.get(i),
    #                 mean_mode_vertices_dict.get(j),
    #                 mean_mode_vertices_dict.get(u),
    #                 mean_mode_vertices_dict.get(v),
    #             ]
    #         )

    #         if i == u and j == v:
    #             # Do it manually for autocorrelations
    #             # Most of the time it's the repeating thing, but sometimes it's not
    #             # e.g. when there are edge modes involved

    #             mode_i_vertices = mode_vertices_dict.get(i)
    #             mode_j_vertices = mode_vertices_dict.get(j)
    #             mode_u_vertices = mode_vertices_dict.get(u)
    #             mode_v_vertices = mode_vertices_dict.get(v)

    #             # Get the integration domain
    #             # This part does the geometry with the 8D region being intersected
    #             # by hyperplanes
    #             cartesian_product = geometry_utils.iterated_cartesian_product(
    #                 [
    #                     mode_i_vertices,
    #                     mode_j_vertices,
    #                     mode_u_vertices,
    #                     mode_v_vertices,
    #                 ]
    #             )
    #             reduced_intersection = (
    #                 geometry_utils.get_intersection_vertices(
    #                     cartesian_product
    #                 )[:, columns_to_keep]
    #             )
    #             reduced_hull = scipy.spatial.ConvexHull(
    #                 reduced_intersection, qhull_options="QJ"
    #             )
    #             # centroid = (
    #             #     xp.mean(cartesian_product, axis=0)
    #             #     if is_eight_dimensions
    #             #     else xp.mean(reduced_intersection, axis=0)
    #             # )
    #             volume = reduced_hull.volume
    #         else:
    #             volume = repeating_volume

    #         # Set up arrays with derived integration domains
    #         if integration_method == "cubature":
    #             centroid_expanded = xp.tile(
    #                 centroid, (reduced_hull.simplices.shape[0], 1, 1)
    #             )
    #             new_simplex_array = xp.concatenate(
    #                 [
    #                     xp.asarray(
    #                         reduced_hull.points[reduced_hull.simplices]
    #                     ),
    #                     centroid_expanded,
    #                 ],
    #                 axis=1,
    #             )
    #         elif integration_method == "midpoint":
    #             new_midpoint_array = xp.array([centroid])
    #             new_volume_array = xp.array([volume])

    #         # Add computed geometric quantities to task dictionaries
    #         for wave_block in WAVE_BLOCKS:
    #             wave_block_one, wave_block_two = wave_block.split(",")
    #             for block in BLOCKS:
    #                 block_one, block_two = block.split(",")

    #                 # Check if the mean needs to be calculated for this
    #                 # particular wave_block, block pair
    #                 if indices not in covariance_indices.get(
    #                     wave_block, {}
    #                 ).get(block, set()):
    #                     continue

    #                 # Add domain to integral task
    #                 if integration_method == "cubature":
    #                     old_stack_length = len(
    #                         covariance_task_dict[wave_block][
    #                             block
    #                         ].simplex_array
    #                     )
    #                     new_stack_length = old_stack_length + len(
    #                         new_simplex_array
    #                     )

    #                     covariance_task_dict[wave_block][
    #                         block
    #                     ].simplex_array = xp.vstack(
    #                         (
    #                             covariance_task_dict[wave_block][
    #                                 block
    #                             ].simplex_array,
    #                             new_simplex_array,
    #                         )
    #                     )
    #                     pseudo_covariance_task_dict[wave_block][
    #                         block
    #                     ].simplex_array = xp.vstack(
    #                         (
    #                             pseudo_covariance_task_dict[wave_block][
    #                                 block
    #                             ].simplex_array,
    #                             new_simplex_array,
    #                         )
    #                     )

    #                 elif integration_method == "midpoint":
    #                     old_stack_length = len(
    #                         covariance_task_dict[wave_block][
    #                             block
    #                         ].midpoint_array
    #                     )
    #                     new_stack_length = old_stack_length + len(
    #                         new_midpoint_array
    #                     )

    #                     covariance_task_dict[wave_block][
    #                         block
    #                     ].midpoint_array = xp.vstack(
    #                         (
    #                             covariance_task_dict[wave_block][
    #                                 block
    #                             ].midpoint_array,
    #                             new_midpoint_array,
    #                         )
    #                     )
    #                     covariance_task_dict[wave_block][
    #                         block
    #                     ].volume_array = xp.vstack(
    #                         (
    #                             covariance_task_dict[wave_block][
    #                                 block
    #                             ].volume_array,
    #                             new_volume_array,
    #                         )
    #                     )

    #                     pseudo_covariance_task_dict[wave_block][
    #                         block
    #                     ].midpoint_array = xp.vstack(
    #                         (
    #                             covariance_task_dict[wave_block][
    #                                 block
    #                             ].midpoint_array,
    #                             new_midpoint_array,
    #                         )
    #                     )
    #                     pseudo_covariance_task_dict[wave_block][
    #                         block
    #                     ].volume_array = xp.vstack(
    #                         (
    #                             covariance_task_dict[wave_block][
    #                                 block
    #                             ].volume_array,
    #                             new_volume_array,
    #                         )
    #                     )

    #                 # Add sub block locations.
    #                 # Remember that u and v are negated for pseudo_covariance
    #                 # for reciprocal mode grids
    #                 new_slice = slice(old_stack_length, new_stack_length)

    #                 new_covariance_indices = indices
    #                 new_covariance_sub_block_location = (
    #                     new_slice,
    #                     new_covariance_indices,
    #                 )
    #                 covariance_task_dict[wave_block][
    #                     block
    #                 ].sub_block_locations.append(
    #                     new_covariance_sub_block_location
    #                 )

    #                 new_pseudo_covariance_indices = (i, j, -u, -v)
    #                 new_pseudo_covariance_sub_block_location = (
    #                     new_slice,
    #                     new_pseudo_covariance_indices,
    #                 )
    #                 pseudo_covariance_task_dict[wave_block][
    #                     block
    #                 ].sub_block_locations.append(
    #                     new_pseudo_covariance_sub_block_location
    #                 )

    #                 # Execute tasks if RAM usage is getting too high.
    #                 # Re-initialize relevant integration task
    #                 current_ram_usage = system_utils.get_current_ram_usage()
    #                 # if current_ram_usage > integration_task_config.ram_limit:
    #                 if True:
    #                     new_covariance_result = covariance_task_dict[
    #                         wave_block
    #                     ][block].execute_task()
    #                     main_result_list.append_result(new_covariance_result)

    #                     block_location = (wave_block, block)

    #                     covariance_integrand = get_covariance_integrand(
    #                         medium_statistics,
    #                         medium_parameters,
    #                         wave_block_one,
    #                         wave_block_two,
    #                         block_one,
    #                         block_two,
    #                         is_eight_dimensions,
    #                         is_pseudo_covariance=False,
    #                     )

    #                     covariance_task = build_integration_task(
    #                         integration_method=integration_method,
    #                         integrand=covariance_integrand,
    #                         statistic_type="covariance",
    #                         block_location=block_location,
    #                         sub_block_locations=[],
    #                         const_factor=const_factor,
    #                         use_cupy=integration_task_config.use_gpu,
    #                         cubature_scheme=covariance_cubature_scheme,
    #                         use_dirac_density=False,
    #                         is_eight_dimensions=is_eight_dimensions,
    #                     )
    #                     covariance_task_dict[wave_block][
    #                         block
    #                     ] = covariance_task

    #                     new_pseudo_covariance_result = (
    #                         pseudo_covariance_task_dict[wave_block][
    #                             block
    #                         ].execute_task()
    #                     )
    #                     main_result_list.append_result(
    #                         new_pseudo_covariance_result
    #                     )

    #                     block_location = (wave_block, block)

    #                     pseudo_covariance_integrand = get_covariance_integrand(
    #                         medium_statistics,
    #                         medium_parameters,
    #                         wave_block_one,
    #                         wave_block_two,
    #                         block_one,
    #                         block_two,
    #                         is_eight_dimensions,
    #                         is_pseudo_covariance=True,
    #                     )

    #                     pseudo_covariance_task = build_integration_task(
    #                         integration_method=integration_method,
    #                         integrand=pseudo_covariance_integrand,
    #                         statistic_type="pseudo_covariance",
    #                         block_location=block_location,
    #                         sub_block_locations=[],
    #                         const_factor=const_factor,
    #                         use_cupy=integration_task_config.use_gpu,
    #                         cubature_scheme=covariance_cubature_scheme,
    #                         use_dirac_density=False,
    #                         is_eight_dimensions=is_eight_dimensions,
    #                     )
    #                     pseudo_covariance_task_dict[wave_block][
    #                         block
    #                     ] = pseudo_covariance_task

    #     # Execute remaining tasks
    #     for wave_block in WAVE_BLOCKS:
    #         for block in BLOCKS:
    #             new_covariance_result = covariance_task_dict[wave_block][
    #                 block
    #             ].execute_task()
    #             main_result_list.append_result(new_covariance_result)

    #             new_pseudo_covariance_result = pseudo_covariance_task_dict[
    #                 wave_block
    #             ][block].execute_task()
    #             main_result_list.append_result(new_pseudo_covariance_result)

    #     return main_result_list


def build_integration_task(
    integration_method: str,
    integrand: MathematicalFunction,
    statistic_type: str,
    block_location: tuple[str, str],
    sub_block_locations: list[tuple[slice, tuple[int, int]]],
    const_factor: Numeric,
    use_cupy: bool,
    cubature_scheme: Any = None,
    use_dirac_density: bool = False,
    is_eight_dimensions: bool = True,
) -> IntegrationTask:
    if integration_method == "cubature":
        return CubatureIntegrationTask(
            integrand=integrand,
            statistic_type=statistic_type,
            block_location=block_location,
            sub_block_locations=sub_block_locations,
            const_factor=const_factor,
            use_cupy=use_cupy,
            cubature_scheme=cubature_scheme,
            use_dirac_density=use_dirac_density,
        )
    elif integration_method == "midpoint":
        return MidpointIntegrationTask(
            integrand=integrand,
            statistic_type=statistic_type,
            block_location=block_location,
            sub_block_locations=sub_block_locations,
            const_factor=const_factor,
            use_cupy=use_cupy,
            is_eight_dimensions=is_eight_dimensions,
        )
    else:
        raise ValueError(f"Unknown integration method '{integration_method}'")
