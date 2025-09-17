from qutip import *
import numpy as np
import matplotlib.pyplot as plt
import os
import glob
import subprocess

# -------------------------
# Parameters
# -------------------------
Omega = 1.0
omega_0 = 20.0 * Omega     # Transition frequency much higher than Rabi frequency
Delta = 0.0 * Omega        # Detuning, this case is resonance condition
omega = omega_0 - Delta

# Effective Rabi frequency
Omega_eff = np.sqrt(Delta**2 + Omega**2)
T = 2 * np.pi / Omega_eff  # simulate one Rabi cycle

# Time array — low resolution for fast MacBook rendering
n = 1300  
tlist = np.linspace(0, T, n)

# -------------------------
# Hamiltonian
# -------------------------
def H_t(t, args):
    return -0.5 * omega_0 * sigmaz() + Omega * np.cos(omega * t) * sigmax()

# Initial state
psi0 = basis(2, 1)
result = mesolve(H_t, psi0, tlist, [], [])
states = result.states

# -------------------------
# Bloch coordinates
# -------------------------
def state_to_bloch(state):
    return [expect(sigmax(), state),
            expect(sigmay(), state),
            expect(sigmaz(), state)]

bloch_coords = np.array([state_to_bloch(s) for s in states]).T  # 3 x N

# -------------------------
# Generate frames
# -------------------------
folder = "frames"
if not os.path.exists(folder):
    os.makedirs(folder)

for i in range(len(states)):
    fig = plt.figure(figsize=(16,9 ), dpi=1000)  # 600x600 pixels
    sphere = Bloch(fig=fig)
    sphere.zlabel = ['|g>', '|e>']
    sphere.vector_width = 2
    sphere.point_size = [10]

    # Current vector
    sphere.add_states([states[i]], kind="vector")
    # Trajectory
    x, y, z = bloch_coords
    sphere.add_points([x[:i+1].tolist(), y[:i+1].tolist(), z[:i+1].tolist()])

    sphere.vector_color = ["red"]
    sphere.point_color = ["red"]
    sphere.render()

    # Add text
    fig.text(0.5, 0.02, f"ω₀ = {omega_0:.1f} Ω, Δ = {Delta:.2f} Ω",
             ha='center', fontsize=10)

    plt.savefig(os.path.join(folder, f"frame{i:03d}.png"), bbox_inches='tight')
    plt.close()

# -------------------------
# Create video with ffmpeg
# -------------------------
os.chdir(folder)
subprocess.call([
    'ffmpeg', '-y',
    '-framerate', '15',
    '-i', 'frame%03d.png',
    '-vf', 'scale=trunc(iw/2)*2:trunc(ih/2)*2',  # force even dimensions
    '-r', '20',
    '-pix_fmt', 'yuv420p',
    'bloch_sphere.mp4'
])



# Cleanup frames
for file_name in glob.glob("frame*.png"):
    os.remove(file_name)

print("Video saved as frames/bloch_sphere.mp4")

