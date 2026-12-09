# SPDX-FileCopyrightText: Copyright (c) 2025 Centre for Research and Technology Hellas
# and University of Amsterdam. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from pathlib import Path
from typing import Union
import warnings

import torch
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE


class Hook:

    def __init__(self, name, module, aggregator: dict[str, list[torch.Tensor]]):
        self.name = name
        self.hook = module.register_forward_hook(self.hook_fn)
        self.aggregator = aggregator

    def hook_fn(self, module, input, output):
        aggregator = self.aggregator.get(self.name, [])
        aggregator.append(output.detach().cpu())
        self.aggregator[self.name] = aggregator

    def close(self):
        self.hook.remove()


def _run_tsne(features: torch.Tensor, perplexity: float):
    features = features.numpy().astype("float32", copy=False)

    return TSNE(
        n_components=2,
        perplexity=float(perplexity),
        init="pca",
        learning_rate="auto",
        random_state=42,
    ).fit_transform(features)


def _save_tsne_plot(features, targets, plot_file, perplexity):
    tsne_embed = _run_tsne(features, perplexity)

    plt.figure(figsize=(5, 5))
    plt.scatter(
        tsne_embed[:, 1],
        tsne_embed[:, 0],
        c=targets.numpy(),
        cmap="PiYG",
        marker=".",
    )
    plt.savefig(plot_file)
    plt.close()


@torch.no_grad()
def visualize_tsne(
    config,
    data_loader,
    data_name,
    model,
    neptune_run,
    verbose: bool = True,
):
    model.eval()
    device = next(model.parameters()).device

    embeddings: dict[str, Union[list[torch.Tensor], torch.Tensor]] = {}
    sca_embeddings: dict[str, Union[list[torch.Tensor], torch.Tensor]] = {}
    targets: list[torch.Tensor] = []
    sca_targets: list[torch.Tensor] = []

    for idx, (images, target, dataset_idx) in enumerate(data_loader):
        assert isinstance(images, list)
        assert len(images) == 1, "Batch size required to be set to 1."

        sample_id = str(dataset_idx.item())

        hook = Hook(
            sample_id,
            model.mfvit.features_processor,
            embeddings,
        )
        sca_hook = Hook(
            sample_id,
            model.to_out,
            sca_embeddings,
        )

        try:
            # Arbitrary-resolution inputs are provided as a list of tensors.
            images = [
                img.to(device, non_blocking=(device.type == "cuda"))
                for img in images
            ]

            # Remove views dimension. Always 1 during inference.
            images = [img.squeeze(dim=1) for img in images]

            model(images, config.MODEL.FEATURE_EXTRACTION_BATCH)

        finally:
            hook.close()
            sca_hook.close()

        embeddings[sample_id] = torch.cat(
            embeddings[sample_id],
            dim=0,
        )
        sca_embeddings[sample_id] = torch.cat(
            sca_embeddings[sample_id],
            dim=0,
        )

        targets.append(
            target.repeat(embeddings[sample_id].size(0))
        )
        sca_targets.append(target)

    if not embeddings:
        warnings.warn("No embeddings were collected. Skipping t-SNE.")
        return

    embeddings = torch.cat(
        [embeddings[str(i)] for i in range(len(embeddings))],
        dim=0,
    )
    targets = torch.cat(targets, dim=0).long()

    sca_embeddings = torch.cat(
        [sca_embeddings[str(i)] for i in range(len(sca_embeddings))],
        dim=0,
    ).squeeze(dim=1)

    sca_targets = torch.cat(sca_targets, dim=0).long()

    def get_perplexities(sample_count: int) -> list[float]:
        if sample_count < 2:
            return []

        values = [
            float(p)
            for p in range(20, 101, 10)
            if p < sample_count
        ]

        if not values:
            values = [
                min(5.0, max(1.0, (sample_count - 1) / 3))
            ]

        return values

    patch_perplexities = get_perplexities(embeddings.size(0))
    image_perplexities = get_perplexities(sca_embeddings.size(0))

    if not patch_perplexities:
        warnings.warn("Insufficient patch embeddings for t-SNE.")
        return

    output_dir = Path(config.OUTPUT) / "embeds_viz"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Patch-level spectral features.
    for perplexity in patch_perplexities:

        plot_file = (
            output_dir
            / f"{data_name}_spectral_vectors_p={perplexity}.png"
        )
        _save_tsne_plot(
            embeddings,
            targets,
            plot_file,
            perplexity,
        )

        plot_file = (
            output_dir
            / f"{data_name}_srs_p={perplexity}.png"
        )
        _save_tsne_plot(
            embeddings[:, :72],
            targets,
            plot_file,
            perplexity,
        )

        plot_file = (
            output_dir
            / f"{data_name}_scv_p={perplexity}.png"
        )
        _save_tsne_plot(
            embeddings[:, 72:],
            targets,
            plot_file,
            perplexity,
        )

    # Image-level spectral features.
    if not image_perplexities:
        warnings.warn("Insufficient image-level embeddings for t-SNE.")
    else:
        for perplexity in image_perplexities:
            plot_file = (
                output_dir
                / f"{data_name}_image_features_p={perplexity}.png"
            )
            _save_tsne_plot(
                sca_embeddings,
                sca_targets,
                plot_file,
                perplexity,
            )
