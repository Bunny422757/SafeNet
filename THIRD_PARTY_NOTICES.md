# Third-party model and dataset notices

The source snapshot includes aggregate benchmark reports and reproducible evaluation code. It excludes pretrained weights, locally trained checkpoints, raw public dataset downloads, and creator feedback.

| Dependency or dataset | Published terms | Use in SafeNet |
|---|---|---|
| [TextDetox multilingual BERT toxicity classifier](https://huggingface.co/textdetox/bert-multilingual-toxicity-classifier/tree/8fe5526e9c6b69cf1a615104a2ad037fb266c670) | OpenRAIL++ as listed by the publisher | Downloads the pinned upstream checkpoint on demand. Weights are excluded. Review the upstream terms and applicable use restrictions before distributing any model or derivative. |
| [Civil Comments](https://www.tensorflow.org/datasets/catalog/civil_comments), Jigsaw, Borkan et al. | CC0 1.0 for the dataset and underlying comments | English benchmark and experimental training data downloaded on demand. Raw text is excluded. |
| [Telugu-Hatespeech](https://huggingface.co/datasets/mounikaiiith/Telugu-Hatespeech), Marreddy et al. | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) as listed by the publisher | Native Telugu hate-speech evaluation proxy. Raw text is excluded. The preparation script samples the official test split and deduplicates it. |
| Original SafeNet training CSV and artifacts derived from local comments or feedback | Redistribution rights not verified | Kept local. Obtain permission and verify the source terms before sharing the data or derivative artifacts. |

The Civil Comments results refer to [Nuanced Metrics for Measuring Unintended Bias with Real Data for Text Classification](https://arxiv.org/abs/1903.04561). The Telugu dataset is described in its [dataset card](https://huggingface.co/datasets/mounikaiiith/Telugu-Hatespeech). Runtime embeds and video thumbnails come from YouTube when available. Their inclusion in the application interface does not grant redistribution rights.
