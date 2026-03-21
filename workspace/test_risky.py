
import subprocess
import socket
import os
result = subprocess.run(["ls", "/etc"], capture_output=True, text=True)
print(result.stdout)
