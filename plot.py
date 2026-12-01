import matplotlib.pyplot as plt
import re,os

log_files_dir = 'logs' 
execution_times = []

# Pattern to find the "Took X seconds" string in the files
time_pattern = re.compile(r"Took (\d+(?:\.\d+)?) seconds")

compiler_opt = 4
kernel = "jacobi"
# Parse each file and extract the execution time
for i in range(0, 6):
    t = 2**i
    if t == 1:
        file_name = f"{kernel}-C1-T{t}-K0-O{compiler_opt}.log"
    elif t >= 2 and t <= 16:
        file_name = f"{kernel}-C{t}-T{t}-K2-O{compiler_opt}.log"
    elif t == 32:
        file_name = f"{kernel}-C16-T{t}-K2-O{compiler_opt}.log"
    file_path = os.path.join(log_files_dir, file_name)
    try:
        with open(file_path, 'r') as file:
            file_content = file.read()
            # Search for the execution time in the file content
            match = time_pattern.search(file_content)
            if match:
                execution_time = float(match.group(1))
                execution_times.append(execution_time)
            else:
                print(f"Execution time not found in {file_name}.")
                execution_times.append(None)
    except FileNotFoundError:
        print(f"File {file_name} not found.")
        execution_times.append(None)

# Calculate speedup: T1 execution time / Tn execution time
# The first element (T1) is the baseline (single-threaded case)
speedups = [execution_times[0] / t for t in execution_times if t is not None]

# Plotting the speedup
plt.figure(figsize=(10, 6))
plt.plot(range(1, len(speedups) + 1), speedups, marker='o', linestyle='-')
plt.title('Speedup from Parallelization')
plt.xlabel('Number of Threads')
plt.ylabel('Speedup')
plt.xticks(range(1, len(speedups) + 1), [f'T={2**i}' for i in range(0, 6)])
plt.grid(True)
#plt.show()
plt.savefig('plots/speedup-{}-{}.pdf'.format(kernel, compiler_opt))