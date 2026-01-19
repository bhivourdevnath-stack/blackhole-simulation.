"""
Black Hole and Planet Gravitational Simulation
Using classical Newtonian mechanics to simulate orbital motion
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

# ============================================================================
# STEP 1: Define Physical Constants and Parameters
# ============================================================================

# Gravitational constant (m³/kg·s²)
G = 6.674e-11

# Black hole parameters
M_blackhole = 1.989e29  # Mass in kg (about 10 solar masses)
blackhole_pos = np.array([0.0, 0.0])  # Position at origin

# Planet parameters
m_planet = 5.972e24  # Mass in kg (Earth-like mass)
planet_pos = np.array([1.5e10, 0.0])  # Initial position in meters (1 AU from black hole)
planet_vel = np.array([0.0, 3.0e4])  # Initial velocity in m/s (roughly 30 km/s upward)

# Simulation parameters
dt = 3600  # Time step in seconds (1 hour)
total_time = 365 * 24 * 3600  # Total simulation time (1 year in seconds)
num_steps = int(total_time / dt)

print(f"Simulation Configuration:")
print(f"Black hole mass: {M_blackhole:.2e} kg")
print(f"Planet mass: {m_planet:.2e} kg")
print(f"Initial planet position: {planet_pos}")
print(f"Initial planet velocity: {planet_vel}")
print(f"Time step: {dt} seconds ({dt/3600:.1f} hours)")
print(f"Total simulation steps: {num_steps}")

# ============================================================================
# STEP 2: Define Function to Calculate Gravitational Force
# ============================================================================

def gravitational_force(pos_planet, pos_blackhole, M, m):
    """
    Calculate the gravitational force vector on the planet.
    
    Parameters:
    - pos_planet: numpy array [x, y] position of planet
    - pos_blackhole: numpy array [x, y] position of black hole
    - M: mass of black hole
    - m: mass of planet
    
    Returns:
    - force: numpy array [Fx, Fy] force vector on planet
    """
    # Vector from planet to black hole
    r_vec = pos_blackhole - pos_planet
    
    # Distance between planet and black hole
    r = np.linalg.norm(r_vec)  # This calculates sqrt(x² + y²)
    
    # Magnitude of gravitational force: F = G*M*m/r²
    F_magnitude = G * M * m / (r**2)
    
    # Direction: unit vector pointing toward black hole
    r_unit = r_vec / r  # Normalize the vector
    
    # Force vector = magnitude × direction
    force = F_magnitude * r_unit
    
    return force

# ============================================================================
# STEP 3: Numerical Integration Using Velocity Verlet Method
# ============================================================================

def velocity_verlet_step(pos, vel, M_bh, m_p, dt):
    """
    Perform one step of velocity Verlet integration.
    This method is more accurate and energy-conserving than Euler method.
    
    Velocity Verlet Algorithm:
    1. Calculate acceleration at current position: a(t)
    2. Update position: x(t+dt) = x(t) + v(t)*dt + 0.5*a(t)*dt²
    3. Calculate acceleration at new position: a(t+dt)
    4. Update velocity: v(t+dt) = v(t) + 0.5*[a(t) + a(t+dt)]*dt
    
    Parameters:
    - pos: current position
    - vel: current velocity
    - M_bh: black hole mass
    - m_p: planet mass
    - dt: time step
    
    Returns:
    - new_pos: updated position
    - new_vel: updated velocity
    """
    # Step 1: Calculate current acceleration
    # F = ma, so a = F/m
    force_current = gravitational_force(pos, blackhole_pos, M_bh, m_p)
    accel_current = force_current / m_p
    
    # Step 2: Update position
    # Using: x(t+dt) = x(t) + v(t)*dt + 0.5*a(t)*dt²
    new_pos = pos + vel * dt + 0.5 * accel_current * dt**2
    
    # Step 3: Calculate acceleration at new position
    force_new = gravitational_force(new_pos, blackhole_pos, M_bh, m_p)
    accel_new = force_new / m_p
    
    # Step 4: Update velocity using average of old and new acceleration
    # Using: v(t+dt) = v(t) + 0.5*[a(t) + a(t+dt)]*dt
    new_vel = vel + 0.5 * (accel_current + accel_new) * dt
    
    return new_pos, new_vel

# ============================================================================
# STEP 4: Run the Simulation and Store Trajectory
# ============================================================================

# Initialize arrays to store trajectory
positions = np.zeros((num_steps, 2))  # Store x,y positions at each time step
velocities = np.zeros((num_steps, 2))  # Store vx,vy velocities
times = np.zeros(num_steps)  # Store time values

# Set initial conditions
positions[0] = planet_pos
velocities[0] = planet_vel
times[0] = 0

# Current state
current_pos = planet_pos.copy()
current_vel = planet_vel.copy()

print("\nRunning simulation...")

# Main simulation loop
for i in range(1, num_steps):
    # Update position and velocity using Velocity Verlet
    current_pos, current_vel = velocity_verlet_step(
        current_pos, current_vel, M_blackhole, m_planet, dt
    )
    
    # Store the results
    positions[i] = current_pos
    velocities[i] = current_vel
    times[i] = i * dt
    
    # Progress indicator (print every 10% of simulation)
    if i % (num_steps // 10) == 0:
        progress = (i / num_steps) * 100
        print(f"Progress: {progress:.0f}%")

print("Simulation complete!")

# Calculate some orbital properties for verification
distances = np.linalg.norm(positions, axis=1)  # Distance from black hole
print(f"\nOrbital Statistics:")
print(f"Minimum distance: {distances.min():.2e} m")
print(f"Maximum distance: {distances.max():.2e} m")
print(f"Average distance: {distances.mean():.2e} m")

# ============================================================================
# STEP 5: Create Animated Visualization
# ============================================================================

# Create figure and axis
fig, ax = plt.subplots(figsize=(10, 10))
ax.set_aspect('equal')
ax.set_facecolor('black')
fig.patch.set_facecolor('black')

# Set up the plot limits (with some padding)
max_dist = distances.max() * 1.2
ax.set_xlim(-max_dist, max_dist)
ax.set_ylim(-max_dist, max_dist)

# Labels and title
ax.set_xlabel('X Position (m)', color='white', fontsize=12)
ax.set_ylabel('Y Position (m)', color='white', fontsize=12)
ax.set_title('Black Hole and Planet Orbital Simulation\n(Classical Newtonian Mechanics)', 
             color='white', fontsize=14, fontweight='bold')
ax.tick_params(colors='white')

# Draw the black hole at center
black_hole = plt.Circle((0, 0), max_dist*0.02, color='white', zorder=5)
ax.add_patch(black_hole)
ax.text(0, -max_dist*0.15, 'Black Hole', color='white', ha='center', fontsize=10)

# Initialize planet and trajectory
planet, = ax.plot([], [], 'o', color='cyan', markersize=8, label='Planet', zorder=4)
trajectory, = ax.plot([], [], '-', color='cyan', alpha=0.4, linewidth=1, label='Trajectory')

# Time text
time_text = ax.text(0.02, 0.98, '', transform=ax.transAxes, color='white',
                    verticalalignment='top', fontsize=10,
                    bbox=dict(boxstyle='round', facecolor='black', alpha=0.7))

# Info text
info_text = ax.text(0.02, 0.88, 
                    f'Black Hole Mass: {M_blackhole:.2e} kg\nPlanet Mass: {m_planet:.2e} kg',
                    transform=ax.transAxes, color='white',
                    verticalalignment='top', fontsize=9,
                    bbox=dict(boxstyle='round', facecolor='black', alpha=0.7))

ax.legend(loc='upper right', fontsize=10, facecolor='black', edgecolor='white', 
          labelcolor='white')
ax.grid(True, alpha=0.2, color='white')

# Animation function
def animate(frame):
    """
    Update function for animation.
    frame: current frame number (corresponds to time step)
    """
    # Update planet position
    planet.set_data([positions[frame, 0]], [positions[frame, 1]])
    
    # Update trajectory (show path up to current frame)
    trajectory.set_data(positions[:frame+1, 0], positions[:frame+1, 1])
    
    # Update time display
    current_time_days = times[frame] / (24 * 3600)
    time_text.set_text(f'Time: {current_time_days:.1f} days')
    
    return planet, trajectory, time_text

# Create animation
# We'll show every 10th frame to make it faster
frame_skip = 10
frames_to_show = range(0, num_steps, frame_skip)

print(f"\nCreating animation with {len(frames_to_show)} frames...")

anim = FuncAnimation(fig, animate, frames=frames_to_show, 
                    interval=20, blit=True, repeat=True)

plt.tight_layout()
plt.show()

print("\nSimulation visualization complete!")