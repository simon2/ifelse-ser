#pragma once
#include "rs_kernel.h"

// The problem data of RSBench on the host: per nuclide its poles and windows, and the 12
// materials of the Hoogenboom-Martin reactor model.
SimulationData initialize_simulation( Input input );

// Copies the problem data to the device and allocates the per-lookup verification array.
SimulationData move_simulation_data_to_device( Input in, SimulationData SD );
