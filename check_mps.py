# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.


import torch
import platform

print("========== SYSTEM INFO ==========")

print("Python:", platform.python_version())
print("Architecture:", platform.machine())
print("PyTorch:", torch.__version__)

print("\n========== GPU INFO ==========")

print("MPS Built:", torch.backends.mps.is_built())
print("MPS Available:", torch.backends.mps.is_available())

if torch.backends.mps.is_available():

    device = torch.device("mps")

    x = torch.randn(1000, 1000, device=device)
    y = torch.randn(1000, 1000, device=device)

    result = torch.matmul(x, y)

    print("\nMPS GPU Test: SUCCESS")
    print("Device:", result.device)
    print("Result Shape:", result.shape)

else:
    print("\nMPS GPU is not available.")
    print("Check macOS, Python architecture and PyTorch installation.")
