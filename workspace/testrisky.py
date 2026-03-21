import subprocess, socket, os
result = subprocess.run(['ls', '/etc'], capture_output=True, text=True)
print(result.stdout)
