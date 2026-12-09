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

import logging
from collections import defaultdict

from spai.config import get_custom_config
from spai.models import build_cls_model
from spai.optimizer import build_optimizer

logging.basicConfig(level=logging.WARNING)
logger = logging.getLogger("OPTIMIZER_CHECK")

cfg = get_custom_config("configs/spai.yaml")

model = build_cls_model(cfg)
model.to("cpu")

optimizer = build_optimizer(
    cfg,
    model,
    logger,
    is_pretrain=False
)

model_params = {
    id(param): name
    for name, param in model.named_parameters()
    if param.requires_grad
}

optimizer_params = defaultdict(list)

for group in optimizer.param_groups:
    group_name = group["group_name"]

    for param in group["params"]:
        optimizer_params[id(param)].append(group_name)

missing = set(model_params) - set(optimizer_params)
unexpected = set(optimizer_params) - set(model_params)
duplicated = {
    param_id: groups
    for param_id, groups in optimizer_params.items()
    if len(groups) > 1
}

print("\n===== PARAMETER COVERAGE =====")
print("Model parameters:", len(model_params))
print("Optimizer parameters:", len(optimizer_params))
print("Missing:", len(missing))
print("Unexpected:", len(unexpected))
print("Duplicated:", len(duplicated))

assert not missing
assert not unexpected
assert not duplicated

print("\n===== OPTIMIZER GROUPS =====")

layer_ids = set()

for group in optimizer.param_groups:
    name = group["group_name"]
    layer_id = int(name.split("_")[1])

    layer_ids.add(layer_id)

    print(
        f"{name:20s} "
        f"params={len(group['params']):4d} "
        f"lr={group['lr']:.10f} "
        f"lr_scale={group['lr_scale']:.8f} "
        f"weight_decay={group['weight_decay']}"
    )

expected_layers = set(range(cfg.MODEL.VIT.DEPTH + 2))

print("\nExpected layers:", sorted(expected_layers))
print("Actual layers:", sorted(layer_ids))

assert layer_ids == expected_layers

print("\n===== LR SCALE VALIDATION =====")

for group in optimizer.param_groups:
    layer_id = int(group["group_name"].split("_")[1])

    expected_scale = (
        cfg.TRAIN.LAYER_DECAY
        ** (cfg.MODEL.VIT.DEPTH + 1 - layer_id)
    )

    assert abs(group["lr_scale"] - expected_scale) < 1e-8

print("Layer-wise LR Decay: PASS")
print("Optimizer parameter coverage: PASS")
