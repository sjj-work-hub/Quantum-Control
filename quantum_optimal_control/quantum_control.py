"""This module contains some necessary classes and functions for quantum control."""

import IPython.display as display
import operator

import qutip as qt
import qutip_qtrl as qtrl
import qutip_qoc as qoc

import scipy.special as special
import scipy.linalg as linalg
import scipy.optimize as optimize

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation


# ***Bilinear Control System***

class BilinearControlSystem():
    """A class representing a bilinear quantum control system."""

    def __init__(self, drift_hamiltonian, control_hamiltonians, control_amplitudes, tlist):
        """
        Initialize the bilinear quantum control system.

        Parameters
        ----------
        drift_hamiltonian : Qobj 
            The drift Hamiltonian of the system.
        control_hamiltonians : list of Qobj
            A list of control Hamiltonians.
        control_amplitudes :list of array-like
            A list of control amplitude arrays, each defined over the time list.
        tlist : array-like
            A list of time points corresponding to the control amplitudes.
        
        Raises
        ------
        ValueError
            If the number of control Hamiltonians does not match the number of control amplitude arrays.
        ValueError
            If any control amplitude array does not have the same length as tlist.

        Returns
        -------
        None
        """
        if len(control_hamiltonians) != len(control_amplitudes):
            raise ValueError("Number of control Hamiltonians must match number of control amplitudes.")
        if not all(len(amplitude) == len(tlist) for amplitude in control_amplitudes):
            raise ValueError("Each control amplitude array must have the same length as tlist.")
        self.drift_hamiltonian = drift_hamiltonian
        self.control_hamiltonians = control_hamiltonians
        self.control_amplitudes = control_amplitudes
        self.tlist = tlist

    def update_control_amplitudes(self, new_control_amplitudes):
        """
        Update the control amplitudes of the system.

        Parameters
        ----------
        new_control_amplitudes : list of array-like
            A list of new control amplitude arrays, each defined over the time list.
        
        Raises
        ------
        ValueError
            If the number of new control amplitude arrays does not match the number of control Hamiltonians.

        Returns
        -------
        None
        """
        if len(new_control_amplitudes) != len(self.control_hamiltonians):
            raise ValueError("Number of new control amplitude arrays must match number of control Hamiltonians.")
        self.control_amplitudes = new_control_amplitudes
        
    def get_control_amplitudes(self):
        """
        Get the control amplitudes.
        
        Returns
        -------
        list
            A list containing the control amplitudes.
        """
        return self.control_amplitudes

    def plot_control_amplitudes(self, step_plot=False, save_fig=False, file_name="control_amplitudes.png"):
        """
        Plot the given control amplitudes.
        
        Parameters
        ----------
        step_plot : bool, optional
            If True, use a step plot; otherwise, use a line plot. Default is False.
        save_fig : bool, optional
            If True, save the figure to a file. Default is False.
        file_name : str, optional
            The name of the file to save the figure if save_fig is True. Default is "control_amplitudes.png".
        
        Raises
        ------
        ValueError
            If save_fig is True but file_name is not a string.
        
        Returns
        -------
        None
        """
        plt.figure()
        for i, amplitude in enumerate(self.control_amplitudes):
            plt.step(self.tlist, amplitude, label=f"Control {i}", where="post") if step_plot else plt.plot(self.tlist, amplitude, label=f"Control {i}")
        plt.title("Control Amplitudes")
        plt.xlabel("Time")
        plt.ylabel("Amplitude")
        plt.grid()
        plt.legend()
        if save_fig:
            if not isinstance(file_name, str):
                raise ValueError("file_name must be a string.")
            plt.savefig(file_name)
        plt.show()

    def to_qutip_hamiltonian(self):
        """
        Convert the Hamiltonian to a format compatible with QuTiP's control solvers.

        Returns
        -------
        list
            A list containing the drift Hamiltonian followed by pairs of control Hamiltonians and their corresponding control amplitudes.
        """
        return [self.drift_hamiltonian] + [list(p) for p in zip(self.control_hamiltonians, self.control_amplitudes)]
    

# ***Bilinear Control Ensemble***

class BilinearControlEnsemble():
    """A class representing a bilinear quantum control ensemble."""

    def __init__(self, drift_hamiltonian_ensemble, control_hamiltonians, control_amplitudes, tlist, weights):
        """Initialize the attributes."""
        if len(drift_hamiltonian_ensemble) != len(weights):
            raise ValueError("The number of drift Hamiltonians should be same as that of number of weights.")
        if len(control_hamiltonians) != len(control_amplitudes):
            raise ValueError("Number of control Hamiltonians must match number of control amplitudes.")
        if not all(len(amplitude) == len(tlist) for amplitude in control_amplitudes):
            raise ValueError("Each control amplitude array must have the same length as tlist.")
        self.drift_hamiltonian_ensemble = np.array(drift_hamiltonian_ensemble)
        self.num_systems = len(self.drift_hamiltonian_ensemble)
        self.control_hamiltonians = np.array(control_hamiltonians)
        self.control_amplitudes = control_amplitudes
        self.__tlist = tlist
        self.weights = np.array(weights)
        self.__select_reference_system(ens_idx=0)
        self.__build_ensemble()
        
    def get_ensemble(self):
        """To retrieve the ensemble"""
        return self.__ensemble
    
    def update_control_amplitudes(self, new_control_amplitudes):
        """Update the control amplitudes of the system."""
        if len(new_control_amplitudes) != len(self.control_hamiltonians):
            raise ValueError("Number of new control amplitude arrays must match number of control Hamiltonians.")
        self.control_amplitudes = new_control_amplitudes
        self.__select_reference_system(ens_idx=0)

    def get_control_amplitudes(self):
        """Get the control amplitudes."""
        self.__reference_system.get_control_amplitudes()

    def plot_control_amplitudes(self, step_plot=False, save_fig=False, file_name="control_amplitudes.png"):
        """Plot the given control amplitudes."""
        self.__reference_system.plot_control_amplitudes(step_plot, save_fig, file_name)

    def to_qutip_ensemble(self):
        """Convert the ensemble to a format compatible with QuTiP's control solvers."""
        qutip_dict = {}
        for i in range(self.num_systems):
            qutip_dict[f"System {i}"] = self.__ensemble[f"System {i}"].to_qutip_hamiltonian()
        return qutip_dict
    
    def __select_reference_system(self, ens_idx=0):
        """Select a reference system for getting ensemble level information."""
        self.__reference_system = BilinearControlSystem(
                self.drift_hamiltonian_ensemble[ens_idx],
                self.control_hamiltonians,
                self.control_amplitudes,
                self.__tlist
                )

    def __build_ensemble(self):
        """Build the ensemble of systems corresponding to each drift Hamiltonian."""
        self.__ensemble = {}
        for i, drift_hamiltonian in enumerate(self.drift_hamiltonian_ensemble):
            self.__ensemble[f"System {i}"] = BilinearControlSystem(
                drift_hamiltonian,
                self.control_hamiltonians,
                self.control_amplitudes,
                self.__tlist
                )


# ***Gradient Based Optimizers***

class GradientBasedOptimizer():
    """An attempt to implement a gradient-based optimization algorithm for quantum optimal control."""

    def __init__(self, drift_hamiltonian, control_hamiltonians, target_unitary, tlist):
        """Initialize the attributes."""
        drift_hamiltonian, target_unitary = self.__to_numpy([drift_hamiltonian, target_unitary])
        control_hamiltonians = self.__to_numpy(control_hamiltonians) # control_hamiltonians is a list
        self.drift_hamiltonian = drift_hamiltonian
        self.control_hamiltonians = np.array(control_hamiltonians)
        self.target_unitary = target_unitary
        self._tlist = tlist
        # Index of dtarray will be 1 less than tlist.
        self._dtarray = np.diff(self._tlist)
        self._truncated_tlist = self._tlist[:-1] # For QuTiP SESolve
        self.__optimized = False

        # Following attributes has to be redefined in the derived classes.
        self._subsets, self._tindices = self._determine_subsets()
        
    def optimize(self, initial_control_amplitudes, optimization_parameters, disp=True):
        """Optimize the pulse sequence."""
        if len(initial_control_amplitudes) != len(self.control_hamiltonians):
            raise ValueError("Initial control amplitudes must be equal in length to control Hamiltonians.")
        
        self.__control_amplitudes = np.array(initial_control_amplitudes) # n_ctrl x tlist 2D array
        print(f"Initial amplitudes : {self.__control_amplitudes}")
        self.optimization_parameters = optimization_parameters
        self.__disp = disp

        for counter, dtsubarray in enumerate(self._subsets):
            self.__subs_counter, self.__dtsubarray = counter, dtsubarray
            print(f"\nSubset counter : {self.__subs_counter}")
            print(f"\nOptimizing for subset : {self.__dtsubarray}")
            # Control is constant for (t_k-1, t_k) and is labeled by t_k
            self.__selected_tindices = self._tindices[self.__subs_counter]
            print(f"\nSelected time indices : {self.__selected_tindices}")
            self.__selected_amplitudes = self.__control_amplitudes[:, self.__selected_tindices]
            print(f"\nSelected amplitudes : {self.__selected_amplitudes}")
            self.__propagator_array = self.__get_propagator_array(self.__dtsubarray)
            self.__total_propagator = self.__calculate_total_propagator()
            self.__current_fidelity = self.__calculate_fidelity()
            self.__current_infidelity = 1 - self.__current_fidelity
            if self.__current_infidelity > self.optimization_parameters["target_infidelity"]:
                self.__gradient_based_updation()
        
        self.__optimized = True
        return self.__optimization_result()
    
    def get_results(self):
        """Print the optimization results."""
        if not self.__optimized:
            raise RuntimeError("The method optimize() must be called before this.")
        within_tolerance = True if self.__current_fidelity >= 1 - self.optimization_parameters["target_infidelity"] else False
        print(f"Current infidelity : {self.__current_infidelity}")
        print(f"Current fidelity : {self.__current_fidelity}")
        print(f"Final unitary : \n{self.__total_propagator}")
        print(f"Achieved the target fidelity : {within_tolerance}")

    def _determine_subsets(self):
        """Calculate the subset required."""
        # This is a placeholder function. The actual implementation will depend on the specific subset selection strategy.
        pass
    
    def __calculate_fidelity(self):
        """Calculate the fidelity of the current control sequence."""
        normalized_overlap = self.__get_overlap()["normalized_overlap"]
        return np.abs(normalized_overlap)**2 # Fidelity

    def __objective_function(self, control_parameters):
        """Calculate the objective function for the optimization."""
        # Reshape the 1D array back to the original 2D shape
        self.__selected_amplitudes = control_parameters.reshape(self.__selected_amplitudes.shape)
        self.__propagator_array = self.__get_propagator_array(self.__dtsubarray)
        self.__forward_array = self.__get_forward_backward_propagators()["forward"]
        self.__backward_array = self.__get_forward_backward_propagators()["backward"]
        self.__total_propagator = self.__forward_array[-1]
        fidelity = self.__calculate_fidelity()
        infidelity_gradients = self.__get_infidelity_gradients()
        infidelity = 1 - fidelity
        self.__fun_counter += 1 if self.__disp else None
        print(f"Function evaluation count : {self.__fun_counter}, Infidelity : {infidelity}")
        return infidelity, infidelity_gradients
    
    def __gradient_based_updation(self):
        """Calculate the gradient-based step for the current subset."""
        # Counter to keep track of the number of times the objective function is called.
        self.__fun_counter = 0 if self.__disp else None
        result = optimize.minimize(
            fun=self.__objective_function,
            # Flatten the 2D array to a 1D array for optimization
            x0=self.__selected_amplitudes.flatten(),
            bounds=[self.optimization_parameters["control_bounds"]] * len(self.__selected_amplitudes.flatten()),
            method=self.optimization_parameters["gradient_method"],
            jac=True, # Since, fun returns both the objective function value and the gradient.
            options={
                "maxiter": self.optimization_parameters["max_gradient_steps"], 
                "disp": True,
                "ftol": 1e-15,
                "gtol": self.optimization_parameters["gradient_threshold"]
                }
            )
        self.__selected_amplitudes = result.x.reshape(self.__selected_amplitudes.shape)
        self.__control_amplitudes[:, self.__selected_tindices] = self.__selected_amplitudes
        self.__current_infidelity = result.fun
        self.__current_fidelity = 1 - result.fun
        
    def __optimization_result(self):
        """Return the optimization results."""
        self.__optimized_system = BilinearControlSystem(
            self.drift_hamiltonian, 
            self.control_hamiltonians, 
            self.__control_amplitudes,
            self._truncated_tlist
            )
        return self.__optimized_system
    
    def __get_hamiltonian(self, time_index):
        """Get the Hamiltonian at a specific time index."""
        return self.drift_hamiltonian + np.einsum(
            "n, njk -> jk",
            self.__selected_amplitudes[:, time_index],
            self.control_hamiltonians
            )
    
    def __get_propagator(self, time_index):
        """Calculate the exponentials required for the propagator."""
        return linalg.expm(-1j * self.__get_hamiltonian(time_index) * self.__dtsubarray[time_index])
    
    def __get_propagator_array(self, dtarray):
        """Return an array of propagators."""
        return np.array([self.__get_propagator(i) for i in range(len(dtarray))])
    
    def __calculate_total_propagator(self): # REQUIRE PROGRAM OPTIMIZATION
        """Calculate the total propagators for the current control sequence."""
        return np.linalg.multi_dot(self.__propagator_array[::-1])

    def __get_overlap(self):
        """Calculate the overlap between the target unitary and the total propagator."""
        normalization_factor = self.target_unitary.shape[0]
        # Taking the trace using einsum
        overlap = np.einsum("kl, lk ->", self.target_unitary.conj().T, self.__total_propagator)
        normalized_overlap = overlap / normalization_factor # g-function in Machnes et. al. 2011
        results = {
            "normalization_factor" : normalization_factor,
            "overlap" : overlap,
            "normalized_overlap" : normalized_overlap
            }
        return results

    def __get_forward_backward_propagators(self):
        """
        Calculate the forward and backward propagators for each time slot k.
        Forward and backward propagators are calculated in the opposite directions.
        That is, forward propagator calculation is started from the initial time & 
        backward propagator calculation is started from the final time.
        """
        len = self.__propagator_array.shape[0]
        forward_array = np.empty(self.__propagator_array.shape, dtype=complex)
        backward_array = np.empty(self.__propagator_array.shape, dtype=complex)
        forward_array[0] = self.__propagator_array[0]
        backward_array[-1] = self.target_unitary.conj().T
        for k in range(1, len):
            forward_array[k] = self.__propagator_array[k] @ forward_array[k-1]
            backward_array[-(k+1)] = backward_array[-k] @ self.__propagator_array[len-k]
        return {"forward": forward_array, "backward": backward_array}

    def __get_infidelity_gradients(self):
        """
        Calculate the gradients of infidelity.
        dI/du_k = -dF/du_k
        Therefore, a negative sign is used in the gradient calculation.
        Reference: Machnes et. al. 2011.
        """
        norm_factor = self.__get_overlap()["normalization_factor"]
        norm_overlap = self.__get_overlap()["normalized_overlap"]
        num_ctrls, num_slots = self.__selected_amplitudes.shape
        gradients = np.zeros((num_ctrls, num_slots))
        for j in range(num_ctrls):
            for k in range(num_slots):
                propagator_derivative = self.__calculate_propagator_derivatives(j, k)
                product = self.__backward_array[k] @ propagator_derivative @ self.__forward_array[k-1]
                factor = np.trace(norm_overlap.conj() * product)
                gradients[j, k] = -1 * (2/norm_factor) * np.real(factor) # -1 is crucial for infidelity gradient.
        return gradients

    def __calculate_propagator_derivatives(self, ctrl_index, slot_index):
        """
        Calculate the derivative of the propagator with respect to the control amplitudes.
        The Frechet derivative of -i Delta t H in the direction -i Delta t H_j 
        is used to calculate the derivative of the matrix exponential.
        """
        matrix = -1j * self.__dtsubarray[slot_index] * self.__get_hamiltonian(slot_index)
        matrix_direction = -1j * self.__dtsubarray[slot_index] * self.control_hamiltonians[ctrl_index]
        propagator_derivative = linalg.expm_frechet(matrix, matrix_direction, compute_expm=False)
        return propagator_derivative
    
    def __to_numpy(self, qobjects):
        """Convert the qutip's QObj to numpy NDArray"""
        np_objects = []
        for qobject in qobjects:
            if isinstance(qobject, qt.Qobj):
                np_objects.append(qobject.full())
            else:
                np_objects.append(qobject)
        return np_objects

class GrapeOptimizer(GradientBasedOptimizer):
    """An implementation of the GRAPE optimization algorithm for quantum optimal control."""

    def __init__(self, drift_hamiltonian, control_hamiltonians, target_unitary, tlist):
        """Initialize the attributes."""
        super().__init__(drift_hamiltonian, control_hamiltonians, target_unitary, tlist)

    def _determine_subsets(self):
        """Calculate the subset and time indices required."""
        # For GRAPE, we can use the entire time list as a single subset
        return [self._dtarray], [np.arange(len(self._dtarray))]

class KrotovOptimizer(GradientBasedOptimizer):
    """An implementation of the Krotov optimization algorithm for quantum optimal control."""

    def __init__(self, drift_hamiltonian, control_hamiltonians, target_unitary, tlist):
        """Initialize the attributes."""
        super().__init__(drift_hamiltonian, control_hamiltonians, target_unitary, tlist)

    def _determine_subsets(self):
        """Calculate the subset required."""
        return [self._dtarray[i:i+2] for i in range(len(self._tlist)-1)]

class HybridOptimizer(GradientBasedOptimizer):
    """An implementation of a hybrid optimization algorithm for quantum optimal control."""

    def __init__(self, drift_hamiltonian, control_hamiltonians, target_unitary, tlist):
        """Initialize the attributes."""
        super().__init__(drift_hamiltonian, control_hamiltonians, target_unitary, tlist)

    def _determine_subsets(self):
        """Calculate the subset required."""
        pass
    

# ***Ensemble Optimizers***

class EnsembleFactory():
    """A class for dealing with the ensembles."""

    def __init__(self, num_members):
        """Initialize the attributes."""
        self.num_members = num_members

    def create_from_function(self, func, args=()):
        """Create the ensemble of objects for the given function."""
        iterator = map(lambda ens_idx : func(ens_idx, *args), range(self.num_members))
        ensemble = np.fromiter(iterator, dtype=object)
        return ensemble

class EnsembleOptimizer():
    """A class to implement an ensemble optimizer."""

    def __init__(self, drift_hamiltonian_ensemble, control_hamiltonians, target_unitary, tlist, weights):
        """Initialize the attibutes."""
        if len(drift_hamiltonian_ensemble) != len(weights):
            raise ValueError("The number of drift Hamiltonians should be same as that of number of weights.")
        drift_hamiltonian_ensemble = self.__to_numpy(drift_hamiltonian_ensemble) # drift_hamiltonian_ensemble is a list
        control_hamiltonians = self.__to_numpy(control_hamiltonians) # control_hamiltonians is a list
        target_unitary = self.__to_numpy([target_unitary])[0]
        self.drift_hamiltonian_ensemble = np.array(drift_hamiltonian_ensemble)
        self.num_systems = len(self.drift_hamiltonian_ensemble)
        self.control_hamiltonians = np.array(control_hamiltonians)
        self.target_unitary = target_unitary
        self._tlist = tlist
        # Index of dtarray will be 1 less than tlist.
        self._dtarray = np.diff(self._tlist)
        self._truncated_tlist = self._tlist[:-1] # For QuTiP SESolve
        self.weights = np.array(weights)
        self._optimized = False
        self._factory = EnsembleFactory(self.num_systems)

        # Dummy initializaions; These will be properly initialized in child classes.
        self._control_amplitudes = None
        self._total_propagator_ensemble = None
        self._current_fidelity = None
        self._current_infidelity = None
        
    def get_results(self):
        """Print the results of the optimization."""
        if not self._optimized:
            raise RuntimeError("The method optimize() must be called before this.")
        print(f"Current infidelity : {self._current_infidelity}")
        print(f"Current fidelity : {self._current_fidelity}")
        print(f"Final unitaries for each systems : \n{self._total_propagator_ensemble}")
        print(f"Individual fidelities : {self._individual_fidelities}")
        print(f"Individual infidelities : {self._individual_infidelities}")

    def _calculate_fidelity(self):
        """Calculate the fidelity of the current control sequence."""
        overlap_ensemble = self._factory.create_from_function(self._get_overlap)
        norm_overlap_ensemble = np.stack(np.fromiter(map(operator.itemgetter("normalized_overlap"), overlap_ensemble), dtype=object))
        individual_fidelities = np.abs(norm_overlap_ensemble)**2
        self._individual_fidelities = individual_fidelities
        self._individual_infidelities = 1- self._individual_fidelities
        return np.sum(self.weights * individual_fidelities)  # Fidelity
    
    def _get_overlap(self, ens_idx):
        """Calculate the overlap between the target unitary and the total propagator."""
        total_propagator = self._total_propagator_ensemble[ens_idx]
        normalization_factor = self.target_unitary.shape[0]
        # Taking the trace using einsum
        overlap = np.einsum("kl, lk ->", self.target_unitary.conj().T, total_propagator)
        normalized_overlap = overlap / normalization_factor # g-function in Machnes et. al. 2011
        results = {
            "normalization_factor" : normalization_factor,
            "overlap" : overlap,
            "normalized_overlap" : normalized_overlap
            }
        return results
    
    def _optimization_result(self):
        """Return the optimization results."""
        self.__optimized_ensemble = BilinearControlEnsemble(
            self.drift_hamiltonian_ensemble, 
            self.control_hamiltonians, 
            self._control_amplitudes,
            self._truncated_tlist,
            self.weights
            )
        return self.__optimized_ensemble

    def __to_numpy(self, qobjects):
        """Convert the qutip's QObj to numpy NDArray"""
        np_objects = []
        for qobject in qobjects:
            if isinstance(qobject, qt.Qobj):
                np_objects.append(qobject.full())
            else:
                np_objects.append(qobject)
        return np_objects

class GradientBasedEnsembleOptimizer(EnsembleOptimizer):
    """An attempt to implement a robust gradient-based optimization algorithm for quantum optimal control."""

    def __init__(self, drift_hamiltonian_ensemble, control_hamiltonians, target_unitary, tlist, weights):
        """Initialize the attributes."""
        super().__init__(drift_hamiltonian_ensemble, control_hamiltonians, target_unitary, tlist, weights)

        # Following attributes has to be redefined in the derived classes.
        self._subsets, self.__tindices = self._determine_subsets()

    def optimize(self, initial_control_amplitudes, optimization_parameters, disp=True):
        """Optimize the pulse sequence."""
        if len(initial_control_amplitudes) != len(self.control_hamiltonians):
            raise ValueError("Initial control amplitudes must be equal in length to control Hamiltonians.")
        
        self._control_amplitudes = np.array(initial_control_amplitudes) # n_ctrl x tlist 2D array
        print(f"Initial amplitudes : {self._control_amplitudes}")
        self.optimization_parameters = optimization_parameters
        self.__disp = disp

        for counter, dtsubarray in enumerate(self._subsets):
            self.__subs_counter, self.__dtsubarray = counter, dtsubarray
            print(f"\nSubset counter : {self.__subs_counter}")
            print(f"\nOptimizing for subset : {self.__dtsubarray}")
            print(f"[TEST] dtsubarray : {len(self.__dtsubarray)}")
            # Control is constant for (t_k-1, t_k) and is labeled by t_k
            self.__selected_tindices = self.__tindices[self.__subs_counter]
            print(f"\nSelected time indices : {self.__selected_tindices}")
            self.__selected_amplitudes = self._control_amplitudes[:, self.__selected_tindices]
            print(f"\nSelected amplitudes : {self.__selected_amplitudes}")
            self.__propagator_array_ensemble = self._factory.create_from_function(
                self.__get_propagator_array,
                )
            print(f"[TEST] Propagator array shape : {self.__propagator_array_ensemble.shape}")
            self._total_propagator_ensemble = self._factory.create_from_function(
                func=self.__calculate_total_propagator
                )
            print(f"[TEST] Total propagator ensemble : {self._total_propagator_ensemble.shape}")
            self._current_fidelity = self._calculate_fidelity()
            self._current_infidelity = 1 - self._current_fidelity
            if self._current_infidelity > self.optimization_parameters["target_infidelity"]:
                self.__gradient_based_updation()
        
        self._optimized = True
        return self._optimization_result()
    
    def get_results(self):
        """Print the optimization results."""
        super().get_results()
        within_tolerance = True if self._current_fidelity >= 1 - self.optimization_parameters["target_infidelity"] else False
        print(f"Achieved the target fidelity : {within_tolerance}")

    def _determine_subsets(self):
        """Calculate the subset required."""
        # This is a placeholder function. The actual implementation will depend on the specific subset selection strategy.
        pass
    
    def __objective_function(self, control_parameters):
        """Calculate the objective function for the optimization."""

        # Reshape the 1D array back to the original 2D shape
        self.__selected_amplitudes = control_parameters.reshape(self.__selected_amplitudes.shape)
        self.__propagator_array_ensemble = self._factory.create_from_function(
            func=self.__get_propagator_array,
            )
        forward_backward_ensemble = self._factory.create_from_function(
            func=self.__get_forward_backward_propagators
            )
        self.__forward_array_ensemble = np.stack(
            np.fromiter(map(operator.itemgetter("forward"), forward_backward_ensemble), dtype=object)
            )
        self.__backward_array_ensemble = np.stack(
            np.fromiter(map(operator.itemgetter("backward"), forward_backward_ensemble), dtype=object)
            )
        self._total_propagator_ensemble = self.__forward_array_ensemble[:, -1] # Last element of forward array is the total propagator.
        fidelity = self._calculate_fidelity()
        infidelity_gradients = self.__get_infidelity_gradients_ensemble()
        infidelity = 1 - fidelity
        self.__fun_counter += 1 if self.__disp else None
        print(f"Function evaluation count : {self.__fun_counter}, Infidelity : {infidelity}") if self.__disp else None

        return infidelity, infidelity_gradients
    
    def __gradient_based_updation(self):
        """Calculate the gradient-based step for the current subset."""
        # Counter to keep track of the number of times the objective function is called.
        self.__fun_counter = 0 if self.__disp else None
        result = optimize.minimize(
            fun=self.__objective_function,
            # Flatten the 2D array to a 1D array for optimization
            x0=self.__selected_amplitudes.flatten(),
            bounds=[self.optimization_parameters["control_bounds"]] * len(self.__selected_amplitudes.flatten()),
            method=self.optimization_parameters["gradient_method"],
            jac=True, # Since, fun returns both the objective function value and the gradient.
            options={
                "maxiter": self.optimization_parameters["max_gradient_steps"], 
                "disp": True,
                "ftol": 1e-15,
                "gtol": self.optimization_parameters["gradient_threshold"]
                }
            )
        self.__selected_amplitudes = result.x.reshape(self.__selected_amplitudes.shape)
        self._control_amplitudes[:, self.__selected_tindices] = self.__selected_amplitudes
        self._current_infidelity = result.fun
        self._current_fidelity = 1 - result.fun
    
    def _get_hamiltonian(self, ens_idx, time_index):
        """Get the Hamiltonian at a specific time index."""
        control_term = np.einsum(
            "n, njk -> jk",
            self.__selected_amplitudes[:, time_index],
            self.control_hamiltonians
            )
        return self.drift_hamiltonian_ensemble[ens_idx] + control_term
    
    def __get_propagator(self, ens_idx, time_index):
        """Calculate the exponentials required for the propagator."""
        return linalg.expm(-1j * self._get_hamiltonian(ens_idx, time_index) * self.__dtsubarray[time_index])
    
    def __get_propagator_array(self, ens_idx):
        """Return an array of propagators."""
        return np.array([self.__get_propagator(ens_idx, i) for i in range(len(self.__dtsubarray))])
    
    def __calculate_total_propagator(self, ens_idx): # REQUIRE PROGRAM OPTIMIZATION
        """Calculate the total propagators for the current control sequence."""
        propagator_array = self.__propagator_array_ensemble[ens_idx]
        return np.linalg.multi_dot(propagator_array[::-1]) # Matrix multiplication is from right to left

    def __get_forward_backward_propagators(self, ens_idx):
        """
        Calculate the forward and backward propagators for each time slot k.
        Forward and backward propagators are calculated in the opposite directions.
        That is, forward propagator calculation is started from the initial time & 
        backward propagator calculation is started from the final time.
        """
        propagator_array = self.__propagator_array_ensemble[ens_idx]
        shape = propagator_array.shape
        n_slots = shape[0]

        forward_array = np.empty(shape, dtype=complex)
        backward_array = np.empty(shape, dtype=complex)
        forward_array[0] = propagator_array[0]
        backward_array[-1] = self.target_unitary.conj().T
        for k in range(1, n_slots):
            forward_array[k] = propagator_array[k] @ forward_array[k-1]
            backward_array[-(k+1)] = backward_array[-k] @ propagator_array[n_slots-k]
        return {"forward": forward_array, "backward": backward_array}

    def __get_infidelity_gradients_ensemble(self):
        """Calculate the gradients of infidelity for the ensemble."""
        gradients_ensemble = self._factory.create_from_function(
            func=self.__get_infidelity_gradients
        )
        # To make the operands compatible for numpy's broadcasting.
        weights_reshaped = self.weights.reshape(self.weights.shape[0], 1, 1)
        return np.sum(weights_reshaped * gradients_ensemble)
        
    def __get_infidelity_gradients(self, ens_idx):
        """
        Calculate the gradients of infidelity.
        dI/du_k = -dF/du_k
        Therefore, a negative sign is used in the gradient calculation.
        Reference: Machnes et. al. 2011.
        """
        forward_array = self.__forward_array_ensemble[ens_idx]
        backward_array = self.__backward_array_ensemble[ens_idx]

        norm_factor = self._get_overlap(ens_idx)["normalization_factor"]
        norm_overlap = self._get_overlap(ens_idx)["normalized_overlap"]

        num_ctrls, num_slots = self.__selected_amplitudes.shape
        gradients = np.zeros((num_ctrls, num_slots))
        constant = -1 * (2/norm_factor) # -1 is crucial for infidelity gradient.
        for j in range(num_ctrls):
            for k in range(num_slots):
                propagator_derivative = self.__calculate_propagator_derivatives(ens_idx, j, k)
                product = backward_array[k] @ propagator_derivative @ forward_array[k-1]
                factor = np.trace(norm_overlap.conj() * product)
                gradients[j, k] = constant * np.real(factor)
        return gradients

    def __calculate_propagator_derivatives(self, ens_idx, ctrl_index, slot_index):
        """
        Calculate the derivative of the propagator with respect to the control amplitudes.
        The Frechet derivative of -i Delta t H in the direction -i Delta t H_j 
        is used to calculate the derivative of the matrix exponential.
        """
        matrix = -1j * self.__dtsubarray[slot_index] * self._get_hamiltonian(ens_idx, slot_index)
        matrix_direction = -1j * self.__dtsubarray[slot_index] * self.control_hamiltonians[ctrl_index]
        propagator_derivative = linalg.expm_frechet(matrix, matrix_direction, compute_expm=False)
        return propagator_derivative

class SimulatedAnnealer(EnsembleOptimizer):
    """A simulated annealing algorithm for global optimization in quantum optimal control."""

    def __init__(self, drift_hamiltonian_ensemble, control_hamiltonians, target_unitary, tlist, weights):
        """Initialize the attributes."""
        super().__init__(drift_hamiltonian_ensemble, control_hamiltonians, target_unitary, tlist, weights)

    def anneal(self, initial_control_amplitudes, annealing_parameters, cooling=False, disp=True):
        """Anneal the control amplitudes."""
        if len(initial_control_amplitudes) != len(self.control_hamiltonians):
            raise ValueError("Initial control amplitudes must be equal in length to control Hamiltonians.")
        self._control_amplitudes = np.array(initial_control_amplitudes) # n_ctrl x tlist 2D array.
        self.__disp = disp
        
        self.update_annealing_parameters(annealing_parameters) # Annealing parameters.
        self.__working_amplitudes = self._control_amplitudes
        self.__propagator_array_ensemble = self._factory.create_from_function(self.__get_propagator_array)
        self._total_propagator_ensemble = self._factory.create_from_function(self.__calculate_total_propagator)
        self.__current_fidelity = self._calculate_fidelity()
        self.__current_infidelity = 1 - self.__current_fidelity
        self.__sproutine_counter = 0 if self.__disp else None
        self.__uproutine_counter = 0 if self.__disp else None
        self._cooling_routine() if cooling else self._perturbations_routine() # Annealing.
        
        self._optimized = True
        return self._optimization_result()

    def update_annealing_parameters(self, new_annealing_parameters):
        """Update the annealing parameters."""
        self.__validate_annealing_parameters(new_annealing_parameters)
        keys = new_annealing_parameters.keys()
        self.__cooling_factor = new_annealing_parameters["cooling_factor"] if "cooling_factor" in keys else None
        self.__cooling_steps = new_annealing_parameters["cooling_steps"] if "cooling_steps" in keys else None
        self.__perturbation_steps = new_annealing_parameters["perturbation_steps"] if "perturbation_steps" in keys else None
        self.__control_bounds = new_annealing_parameters["control_bounds"] if "control_bounds" in keys else None
        if "initial_temperature" in keys:
            self.__initial_temperature = new_annealing_parameters["initial_temperature"]
            self._current_temperature = self.__initial_temperature

    def _perturbations_routine(self):
        """Random perturbations routine."""
        for _ in range(self.__perturbation_steps):
            self.__working_amplitudes = self._control_amplitudes
            control_fidelity = self.__objective_function()
            print(f"Control fidelity : {control_fidelity}")
            trial_amplitudes = self._generate_random_amplitudes()
            self.__working_amplitudes = trial_amplitudes
            trial_fidelity = self.__objective_function()
            print(f"Trial fidelity : {trial_fidelity}")
            fidelity_diff = trial_fidelity - control_fidelity
            print(f"Fidelity difference : {fidelity_diff}")
            threshold_function = self._threshold_function(fidelity_diff)
            print(f"Threshold function : {threshold_function}")
            if fidelity_diff >= threshold_function:
                self._control_amplitudes = trial_amplitudes
                self.__current_fidelity = trial_fidelity
                self.__current_infidelity = 1 - self.__current_fidelity
                self.__sproutine_counter += 1 if self.__disp else None
                print(f"Successfull perturbation routine : {self.__sproutine_counter}") if self.__disp else None
                print(f"Fidelity : {self.__current_fidelity}") if self.__disp else None
            else:
                self.__uproutine_counter += 1 if self.__disp else None
                print(f"Unsuccessfull perturbation routine : {self.__uproutine_counter}") if self.__disp else None
                print(f"Fidelity : {self.__current_fidelity}") if self.__disp else None

    def _cooling_routine(self):
        """Cooling routine."""
        print(f"\nCURRENT TEMPERATURE : {self._current_temperature}\n") if self.__disp else None
        self._perturbations_routine() # For the beginning temperature.
        for _ in range(self.__cooling_steps):
            self._current_temperature = self.__cooling_factor * self._current_temperature
            print(f"\nCURRENT TEMPERATURE : {self._current_temperature}\n") if self.__disp else None
            self._perturbations_routine()

    def _generate_random_amplitudes(self):
        """
        Generating random solutions based on the random draw.
        1 : Change one element of control_parameters (within the bounds)
        2 : Change m random elements of control_parameters (within the bounds)
        3 : Change the whole control parameters.

        Control parameters means flattened array of control amplitudes.
        """
        trial_amplitudes = np.copy(self._control_amplitudes).flatten() # Copying and flattening the control amplitudes.
        len_flat = len(trial_amplitudes) # n_controls x n_time_slots.
        bound_diff = self.__control_bounds[1] - self.__control_bounds[0]
        shift = self.__control_bounds[0]

        random_draw = np.random.randint(low=1, high=4)

        if random_draw == 1:
            random_index = np.random.randint(low=0, high=len_flat)
            random_element = np.random.random_sample() * bound_diff + shift # Within bounds
            trial_amplitudes[random_index] = random_element
        elif random_draw == 2:
            random_size = np.random.randint(low=1, high=len_flat+1) # Added 1, since size $\in$ [1, len_flat].
            random_indices = np.random.choice(len_flat, size=random_size, replace=False) # Unique values
            random_elements = np.random.random_sample(size=random_size) * bound_diff + shift # Within bounds
            trial_amplitudes[random_indices] = random_elements
        elif random_draw == 3:
            random_elements = np.random.random_sample(size=len_flat) * bound_diff + shift # Within bounds
            trial_amplitudes = random_elements

        trial_amplitudes = trial_amplitudes.reshape(self._control_amplitudes.shape) # Reshaping the test amplitudes.
        return trial_amplitudes

    def _threshold_function(self, fidelity_diff):
        """Calculate the threshold function of simulated annealing."""
        exponential = linalg.expm(fidelity_diff/self._current_temperature)
        return -1 * min(1, self._current_temperature*exponential)

    def __objective_function(self):
        """Calculate the objective function for the optimization."""
        self.__propagator_array_ensemble = self._factory.create_from_function(self.__get_propagator_array)
        self._total_propagator_ensemble = self._factory.create_from_function(self.__calculate_total_propagator)
        fidelity = self._calculate_fidelity()
        return fidelity
    
    def __calculate_total_propagator(self, ens_idx): # REQUIRE PROGRAM OPTIMIZATION
        """Calculate the total propagators for the current control sequence."""
        propagator_array = self.__propagator_array_ensemble[ens_idx]
        return np.linalg.multi_dot(propagator_array[::-1]) # Matrix multiplication is from right to left.
    
    def __get_propagator_array(self, ens_idx):
        """Return an array of propagators."""
        return np.array([self.__get_propagator(ens_idx, i) for i in range(len(self._dtarray))])
    
    def __get_propagator(self, ens_idx, time_index):
        """Calculate the exponentials required for the propagator."""
        return linalg.expm(-1j * self.__get_hamiltonian(ens_idx, time_index) * self._dtarray[time_index])

    def __get_hamiltonian(self, ens_idx, time_index):
        """Get the Hamiltonian at a specific time index."""
        control_term = np.einsum(
            "n, njk -> jk",
            self.__working_amplitudes[:, time_index], # Working amplitudes could be control as well as test amplitudes.
            self.control_hamiltonians
            )
        return self.drift_hamiltonian_ensemble[ens_idx] + control_term
    
    def __validate_annealing_parameters(self, dictionary):
        """Validate the dictionary of simulated annealing parameters. If it is invalid raise a ValueError."""
        valid_keys = {"cooling_factor", "cooling_steps", "perturbation_steps", "initial_temperature", "control_bounds"}
        provided_keys = dictionary.keys()
        if not set(provided_keys).issubset(valid_keys):
            invalid_keys = provided_keys - valid_keys
            raise ValueError(f"These keys are invalid : {invalid_keys}")

class GrapeEnsembleOptimizer(GradientBasedEnsembleOptimizer):
    """An implementation of the GRAPE optimization algorithm for quantum optimal control."""

    def __init__(self, drift_hamiltonian_ensemble, control_hamiltonians, target_unitary, tlist, weights):
        """Initialize the attributes."""
        super().__init__(drift_hamiltonian_ensemble, control_hamiltonians, target_unitary, tlist, weights)

    def _determine_subsets(self):
        """Calculate the subset required."""
        # For GRAPE, we can use the entire time list as a single subset
        return [self._dtarray], [np.arange(len(self._dtarray))]
    
    
# ***Bloch Sphere Animation***

class EvolutionVisualizer():
    """A class to create an animation of a state vector on the Bloch sphere."""

    def __init__(self, hamiltonian, psi0, tlist):
        """
        Initialize the class with the Hamiltonian, initial state vector, and time list.

        Parameters
        ----------
        hamiltonian : Qobj
            The Hamiltonian governing the evolution of the state vector.
        psi0 : Qobj
            The initial state vector of the system.
        tlist : array-like
            A list of time points at which to evaluate the state vector for the animation.

        Raises
        ------
        ValueError
            If the Hamiltonian is not a 2x2 Qobj or if the initial state vector is not a 2x1 Qobj.

        Returns
        -------
        None
        """
        if isinstance(hamiltonian, list) and hamiltonian[0].dims != [[2], [2]] or psi0.dims != [[2], [1]]:
            raise ValueError("Hamiltonian must be a 2x2 Qobj and psi0 must be a 2x1 Qobj.")
        elif isinstance(hamiltonian, qt.Qobj) and hamiltonian.dims != [[2], [2]] or psi0.dims != [[2], [1]]:
            raise ValueError("Hamiltonian must be a 2x2 Qobj and psi0 must be a 2x1 Qobj.")
        self.hamiltonian = hamiltonian
        self.psi0 = psi0
        self.tlist = tlist
        self.__sx, self.__sy, self.__sz = qt.sigmax(), qt.sigmay(), qt.sigmaz()

    def create_animation(self, continuous_plot=False):
        """
        Create and display the animation.
        
        Parameters
        ----------
        continuous_plot : bool, optional
            If True, plot the trajectory of the state vector continuously; otherwise, plot only the current position. Default is False.

        Returns
        -------
        IPython.display.HTML
            An HTML object containing the animation of the state vector on the Bloch sphere.
        """
        self.__continuous_plot = continuous_plot
        fig = plt.figure()
        axes = fig.add_subplot(projection='3d')
        self.__sphere = qt.Bloch(axes=axes)
        self.__sphere.vector_width = 2.0
        self.__x_expectations, self.__y_expectations, self.__z_expectations = self.__get_expectations()
        self.__ani = animation.FuncAnimation(fig, self.__animate, frames=len(self.tlist), repeat=False)
        plt.close(fig)
        return display.HTML(self.__ani.to_jshtml())
    
    def save_animation(self, file_name="bloch_sphere_animation.gif", fps=20):
        """
        Save the animation as a GIF file.

        Parameters
        ----------
        file_name : str, optional
            The name of the file to save the animation. Default is "bloch_sphere_animation.gif".
        fps : int, optional
            The frames per second for the saved animation. Default is 20.

        Raises
        ------
        AttributeError
            If the animation has not been created yet.

        Returns
        -------
        None
        """
        try:
            self.__ani.save(file_name, fps=fps, writer="pillow")
        except AttributeError:
            raise AttributeError("Animation not created yet. Please run create_animation() first.")

    def update_system(self, new_hamiltonian=None, new_psi0=None, new_tlist=None):
        """
        Update the Hamiltonian, initial state vector, and/or time list for the animation.

        Parameters
        ----------
        new_hamiltonian : Qobj, optional
            The new Hamiltonian governing the evolution of the state vector. Default is None (no change).
        new_psi0 : Qobj, optional
            The new initial state vector of the system. Default is None (no change).
        new_tlist : array-like, optional
            A new list of time points at which to evaluate the state vector for the animation. Default is None (no change).

        Raises
        ------
        ValueError
            If the new Hamiltonian is not a 2x2 Qobj or if the new initial state vector is not a 2x1 Qobj.
        
        Returns
        -------
        None
        """
        if new_hamiltonian is not None:
            if isinstance(new_hamiltonian, list) and new_hamiltonian[0].dims != [[2], [2]]:
                raise ValueError("Hamiltonian must be a 2x2 Qobj.")
            elif isinstance(new_hamiltonian, qt.Qobj) and new_hamiltonian.dims != [[2], [2]]:
                raise ValueError("Hamiltonian must be a 2x2 Qobj.")
        if new_psi0 is not None and new_psi0.dims != [[2], [1]]:
            raise ValueError("psi0 must be a 2x1 Qobj.")
        if new_hamiltonian is not None:
            self.hamiltonian = new_hamiltonian
        if new_psi0 is not None:
            self.psi0 = new_psi0
        if new_tlist is not None:
            self.tlist = new_tlist
        self.__x_expectations, self.__y_expectations, self.__z_expectations = self.__get_expectations()

    def __get_expectations(self):
        """Evolve the state vector and collect expectation values. """
        result = qt.sesolve(
            H = self.hamiltonian,
            psi0 = self.psi0,
            tlist = self.tlist,
            e_ops = [self.__sx, self.__sy, self.__sz],
        )
        return result.expect[0], result.expect[1], result.expect[2]
    
    def __animate(self, i):
        """Update the Bloch sphere for the i-th frame of the animation. """ 
        self.__sphere.clear()
        self.__sphere.add_vectors([self.__x_expectations[i], self.__y_expectations[i], self.__z_expectations[i]], 'r')
        if self.__continuous_plot:
            for j in range(i):
                self.__sphere.add_arc([self.__x_expectations[j], self.__y_expectations[j], self.__z_expectations[j]], 
                                    [self.__x_expectations[j+1], self.__y_expectations[j+1], self.__z_expectations[j+1]], 'b')
        else:
            self.__sphere.add_points([self.__x_expectations[:i+1], self.__y_expectations[:i+1], self.__z_expectations[:i+1]])
        self.__sphere.render()
    

# ***Pulse Optimization Blackbox : qutip-qoc***

class QocPulseOptimizationBlackbox():
    """An example class for pulse optimization using blackbox algorithms."""

    def __init__(self, drift_hamiltonian_list, control_hamiltonians, gate_name):
        """Initialize with drift and control Hamiltonians."""
        self.drift_hamiltonian_list = drift_hamiltonian_list
        self.control_hamiltonians = control_hamiltonians
        self.gate_name = gate_name

    def optimize(self, target_gate, algorithm, initial_pulses, bounds_list, start_gate, evolution_parameters, termination_parameters, output_file):
        """Initialize the optimization with the target gate, optimization algorithm, etc."""
        self.target_gate = target_gate
        self.algorithm = algorithm.upper()
        self.initial_pulses = initial_pulses
        self.bounds_list = bounds_list
        self.start_gate = start_gate
        self.evolution_parameters = evolution_parameters
        self.termination_parameters = termination_parameters
        self.output_file = output_file
        # Equal time intervals
        self.__time_list = np.linspace(0, self.evolution_parameters["evolution_time"], self.evolution_parameters["n_time_slots"])
        
        # Using qutip_qoc to optimize the pulse
        self.__objectives = self.__objectives_generator() # Generate objectives
        self.__control_parameters = self.__control_parameters_generator() # Generate control parameters
        
        self.__result = qoc.optimize_pulses(
            objectives = self.__objectives,
            control_parameters = self.__control_parameters,
            tlist = self.__time_list,
            algorithm_kwargs = {
                "alg" : self.algorithm,
                "fid_err_targ" : self.termination_parameters["target_infidelity"],
                "max_iter" : self.termination_parameters["max_iterations"],
            },
            #minimizer_kwargs = {
                #"method": "L-BFGS-B",
                #"options": {
                    #"maxiter": self.termination_parameters["max_iterations"],
                    #"ftol": 1e-15,  # Function tolerance 
                    #"gtol": 1e-10,  # Gradient tolerance  
                    #"maxfun": 15000,  # Max function evaluations
                #},
            #}
        )
        self.__result.dump(self.output_file)

    def get_results(self):
        """Return the optimization result."""
        print(f"\n**************Summary**************\n")
        print(f"Termination reason: {self.__result.message}")
        print(f"Infidelity after optimization: {self.__result.infidelity}")
        print(f"Number of iterations completed: {self.__result.n_iters}")
        print(f"Seconds between each iteration: {self.__result.iter_seconds}")
        print(f"Wall time (s): {self.__result.total_seconds}")
        print(f"Optimized Hamiltonians with optimized controls: {self.__result.optimized_H}")

    def plot_results(self, step_plot=False):
        """Plot the optimization results."""
        for index, hamiltonian in enumerate(self.control_hamiltonians):
            initial_controls = self.__result.guess_controls[index]
            optimized_controls = self.__result.optimized_controls[index]
            self.__plot_controls(index+1, initial_controls, optimized_controls, step_plot)

    def __objectives_generator(self):
        """Generate a list of objectives for each drift Hamiltonian."""
        if len(self.drift_hamiltonian_list) == 1:
            objective = qoc.Objective(initial = self.start_gate, 
                                      H = [self.drift_hamiltonian_list[0]] + self.control_hamiltonians, # List concatenation
                                      target = self.target_gate,)
            return objective
        else:
            objectives_list = []
            for drift_hamiltonian in self.drift_hamiltonian_list:
                objective = qoc.Objective(initial = self.start_gate, 
                                        H = [drift_hamiltonian] + self.control_hamiltonians, # List concatenation
                                        target = self.target_gate)
                objectives_list.append(objective)
            return objectives_list
    
    def __control_parameters_generator(self):
        """Generate control parameters for optimization."""
        control_parameters = {}
        for i in range(len(self.control_hamiltonians)):
            control_parameters[f"ctrl_{i}"] = {
                "guess" : self.initial_pulses[i],
                "bounds" : self.bounds_list[i] #[] * self.evolution_parameters["n_time_slots"]
                # Assuming same bounds for all time slots
            }
        return control_parameters

    def __plot_controls(self, control_index, initial_controls, optimized_controls, step_plot):
        """Plot the optimized control pulses."""
        plt.figure()
        plt.suptitle(f"{self.gate_name} - {self.algorithm}")
        plt.subplot(2, 1, 1)
        if step_plot:
            plt.step(self.__time_list, initial_controls, where="post", label="Initial Pulse")
        else:
            plt.plot(self.__time_list, initial_controls, label="Initial Pulse")
        plt.title(f"Control {control_index}: Initial Control Pulse")
        plt.xlabel("Time (s)")
        plt.ylabel("Control amplitude")
        plt.grid(which='major')
        plt.legend()

        plt.subplot(2, 1, 2)
        if step_plot:
            plt.step(self.__time_list, optimized_controls, where="post", label="Final Pulse")
        else:
            plt.plot(self.__time_list, optimized_controls, label="Final Pulse")
        plt.title(f"Control {control_index}: Final Control Pulse")
        plt.xlabel("Time (s)")
        plt.ylabel("Control amplitude")
        plt.grid(which='major')
        plt.legend()
        plt.tight_layout()


# ***Pulse Optimization Blackbox : qutip-qtrl***

class QtrlPulseOptimizationBlackbox():
    """An example class for pulse optimization using blackbox algorithms."""

    def __init__(self, drift_hamiltonian, control_hamiltonians, gate_name):
        """Initialize with drift and control Hamiltonians."""
        self.drift_hamiltonian = drift_hamiltonian
        self.control_hamiltonians = control_hamiltonians
        self.gate_name = gate_name

    def optimize(self, target_gate, algorithm, initial_pulse_type, start_gate, evolution_parameters, termination_parameters, output_file=None):
        """Initialize the optimization with the target gate, optimization algorithm, etc."""
        self.target_gate = target_gate
        self.algorithm = algorithm.upper()
        self.initial_pulse_type = initial_pulse_type
        self.start_gate = start_gate
        self.evolution_parameters = evolution_parameters
        self.termination_parameters = termination_parameters
        self.output_file = output_file

        # Using qutip_qtrl to optimize the pulse
        self.__result = qtrl.pulseoptim.optimize_pulse_unitary(
            H_d = self.drift_hamiltonian, #
            H_c = self.control_hamiltonians, #
            U_0 = self.start_gate, #
            U_targ = self.target_gate, #
            num_tslots = self.evolution_parameters["n_time_slots"], #
            evo_time = self.evolution_parameters["evolution_time"], #
            fid_err_targ = self.termination_parameters["target_infidelity"], #
            min_grad = self.termination_parameters["min_gradient"], #
            max_iter = self.termination_parameters["max_iterations"], #
            max_wall_time = self.termination_parameters["max_wall_time"], ##
            out_file_ext = self.output_file,
            alg = self.algorithm, #
            init_pulse_type = self.initial_pulse_type, #
            gen_stats = True
        )

    def get_result(self, details=True):
        """Return the optimization result."""
        if details:
            self.__result.stats.report()
        print(f"\n**************Summary**************\n")
        print(f"Termination reason: {self.__result.termination_reason}")
        print(f"Final fidelity achieved: {self.__result.fidelity}")
        print(f"Infidelity before optimization: {self.__result.initial_fid_err}")
        print(f"Infidelity after optimization: {self.__result.fid_err}")
        print(f"Reached infidelity target?: {self.__result.goal_achieved}")
        print(f"Final value of the gradient norm: {self.__result.grad_norm_final}")
        print(f"Minimum gradient norm reached?: {self.__result.grad_norm_min_reached}")
        print(f"Number of iterations completed: {self.__result.num_iter}")
        print(f"Exceeded maximum iterations?: {self.__result.max_iter_exceeded}")
        print(f"Wall time (s): {self.__result.wall_time}")
        print(f"Reached wall time limit?: {self.__result.wall_time_limit_exceeded}")

    def get_amplitudes(self, transpose=False):
        """
        Return the initial and final control amplitudes. 
        
        Notes
        -----
        The returned arrays have shape (n_time_slots, n_controls), where n_controls is the number of control Hamiltonians.\n
        Each row represent a time slot, and each column represent a control Hamiltonian.\n
        Take transpose if you want to have shape (n_controls, n_time_slots).
        """
        if transpose:
            return self.__result.initial_amps.T, self.__result.final_amps.T
        else:
            return self.__result.initial_amps, self.__result.final_amps

    def plot_controls(self, save_fig, file_name, step_plot=False):
        """Plot the optimized control pulses."""
        plt.figure()
        plt.suptitle(f"{self.gate_name} - {self.initial_pulse_type} - {self.algorithm}")
        plt.subplot(2, 1, 1)
        if step_plot:
            plt.step(
                self.__result.time,
                np.hstack((self.__result.initial_amps[:, 0], self.__result.initial_amps[-1, 0])),
                where="post",
            )
        else:
            plt.plot(self.__result.time, np.hstack((self.__result.initial_amps[:, 0], self.__result.initial_amps[-1, 0])), label="Initial Pulse")
        plt.title("Initial Control Pulse")
        plt.xlabel("Time (s)")
        plt.ylabel("Control amplitude")
        plt.grid(which='major')
        plt.legend()

        plt.subplot(2, 1, 2)
        if step_plot:
            plt.step(
                self.__result.time,
                np.hstack((self.__result.final_amps[:, 0], self.__result.final_amps[-1, 0])),
                where="post",
            )
        else:
            plt.plot(self.__result.time, np.hstack((self.__result.final_amps[:, 0], self.__result.final_amps[-1, 0])), label="Final Pulse")
        plt.title("Final Control Pulse")
        plt.xlabel("Time (s)")
        plt.ylabel("Control amplitude")
        plt.grid(which='major')
        plt.legend()

        plt.tight_layout()

        if save_fig:
            plt.savefig(file_name)

        plt.show()

