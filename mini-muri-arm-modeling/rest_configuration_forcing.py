from elastica.external_forces import NoForces

class RestConfigurationForcing(NoForces):
    """
    Time-dependent forcing that updates the rod's intrinsic/rest
    strain variables during simulation.

    Parameters
    ----------
    rest_kappa_func : callable
        Function of time returning the desired rest curvature/twist
        array for the rod. Expected shape matches `system.rest_kappa`.

    rest_sigma_func : callable
        Function of time returning the desired rest shear/stretch
        array for the rod. Expected shape matches `system.rest_sigma`.
    """

    def __init__(
        self,
        rest_kappa_func,
        rest_sigma_func,
    ):
        """
        Store user-defined functions for prescribing rest configuration.
        """
        self.rest_kappa_func = rest_kappa_func
        self.rest_sigma_func = rest_sigma_func

    def apply_forces(self, system, time) -> None:
        """
        Update the rod's intrinsic strain state at the current time step.

        Parameters
        ----------
        system : CosseratRod
            Rod system being simulated.

        time : float
            Current simulation time.
        """

        # Update intrinsic bending/twist strain (kappa)
        system.rest_kappa[:] = self.rest_kappa_func(time)

        # Update intrinsic shear/stretch strain (sigma)
        system.rest_sigma[:] = self.rest_sigma_func(time)

