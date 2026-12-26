# Project walkthroughs

[Profile](README.md) · [DressMe](#dressme) · [AgriO](#agrio) · [MediExplain](#mediexplain) · [House price prediction](#house-price-prediction)

## DressMe

**My role in the team.** I worked on multilingual search, image–text encoder selection, calibration, compatibility experiments and the assistant. I also contributed to the React interface and typed API client.

```mermaid
flowchart LR
    Q["Text or photo"] --> E["FashionCLIP encoder"]
    E --> S["Rank catalog vectors"]
    S --> T{"Above threshold?"}
    T -->|Yes| M["Return matches"]
    T -->|No| A["Abstain"]
```

**Try the reasoning.** Imagine searching a small wardrobe for black jeans. If there are none, simply returning the nearest item gives a plausible but wrong answer. I tested how often the app should abstain. [Run the threshold analysis](DressMe_thresholds.ipynb) to see how the best decision changes as you raise the cost of a bad recommendation.

### Which encoder should we ship?

We compared five pretrained encoders on 4,000 generated queries across 6,950 images. Each query searched 30 candidate items. About 30% deliberately had no correct answer. The evaluation used English queries and photos. The multilingual assistant had a separate evaluation.

| Encoder | Text MRR | Photo MRR | Parameters | Median CPU text time |
|---|---:|---:|---:|---:|
| Marqo-FashionSigLIP | 0.9607 | 0.8563 | 203.2M | 107.5 ms |
| ZooClaw-FashionSigLIP2 | 0.9565 | 0.8826 | 375.5M | 112.8 ms |
| SigLIP 2 base | 0.9606 | 0.8369 | 375.2M | 111.9 ms |
| FashionCLIP 2.0 | 0.9520 | 0.8487 | 151.3M | 22.6 ms |
| OpenCLIP B/32 LAION | 0.9233 | 0.8390 | 151.3M | 55.7 ms |

Mean reciprocal rank (MRR) averages 1 / rank of the first correct item on answerable queries. Each encoder used the better text prompt on validation. Timings came from 50 repetitions of one query after five warmups on a four-thread Kaggle CPU. They cover text encoding alone.

**Why we kept FashionCLIP.** The benchmark rule selected ZooClaw after breaking a text tie with photo performance. FashionCLIP was already integrated and had 224.2 million fewer parameters. We kept it under the project deadline. Its text MRR difference from ZooClaw had a paired 95% bootstrap interval of −0.0161 to +0.0066. The photo gap was clearer at −0.0339, with an interval of −0.0486 to −0.0195. We accepted that loss.

### When should we return a match?

With the app's fixed prompt and full-resolution source photos, we chose cutoffs on validation. The saved test tables give the following trade-off.

| Search | Cutoff | Coverage of answerable queries | Precision of returned answers |
|---|---:|---:|---:|
| Text | 0.297 → 0.292 | 61.7% → 67.4% | 90.53% → 89.98% |
| Photo | 0.823 → 0.792 | 18.3% → 30.0% | 79.29% → 77.19% |

Lowering the cutoff increases how often the system answers. It leaves the ranked list unchanged. The linked notebook infers counts from rounded output and checks that each inference is unique. The same test pool informed model selection, so a fresh evaluation would be needed before generalizing to new users.

**Sources.** Team encoder lab, Phases 2–6, using [Fashion Product Images](https://www.kaggle.com/datasets/paramaggarwal/fashion-product-images-dataset) and project splits. Model estimates and timings are recorded run results. The notebook reproduces the aggregate calculations.

**Trace the implementation** · [Encoder](https://github.com/mohamedaziz-ouertatani/DressMe/blob/main/src/phase4/embed_fashionclip.py) → [Calibration](https://github.com/mohamedaziz-ouertatani/DressMe/blob/main/src/phase4/calibrate_search.py) → [Search](https://github.com/mohamedaziz-ouertatani/DressMe/blob/main/backend/app/routers/search.py)

The [assistant evaluation](https://github.com/mohamedaziz-ouertatani/DressMe/blob/main/docs/superpowers/handoff/chat-assistant-state.md) used a separate benchmark. Across five runs of 36 fresh questions, automated checks passed for 96/100 English, 32/40 French, 22/25 Arabic and 6/15 Arabizi responses. The aggregate hides the weakest group. Arabizi had just three distinct questions, so more examples would be needed to generalize.

## AgriO

**My role in the team.** I owned disease detection and decision support. I trained ConvNeXt-Small, EfficientNet-B2 and YOLOv8s, integrated mobile classification and worked on the FastAPI inference service and bilingual advisor.

```mermaid
flowchart TD
    A["Leaf photo"] --> B["Resize to 260 × 260"]
    B --> C["Local TensorFlow Lite model"]
    C --> D["Class prediction"]
    A --> E["Optional online analysis"]
    E --> F["FastAPI and YOLOv8"]
    F --> G["Annotated image and regions"]
```

**Offline walkthrough.** On a configured Android build, switch off networking and choose a leaf photo in the Crop tab. The classifier can run using the bundled model. Reconnect before requesting online analysis. Compare the class prediction with the regions produced by the separate server model.

[Mobile code](https://github.com/hendch/AgriO/blob/main/frontend/src/features/diseaseDetection/diseaseDetectionService.ts) · [Backend service](https://github.com/hendch/AgriO/blob/main/backend/app/modules/disease/segmentation_service.py) · [Advisor](https://github.com/hendch/AgriO/blob/main/backend/app/modules/disease/advisor.py)

**Evaluation boundary.** The seven-disease YOLOv8s detection run achieved 0.771 validation mAP@50. This measures object detection, separate from the 31-class mobile task. Color and segmented versions of a leaf need to be assigned to the same split before reporting generalization.

## MediExplain

**My role in the team.** I led integration, built the router and pipeline, wired the Telegram workflows and wrote the retrieval evaluation. Teammates contributed extraction, voice, labels, prompts, domain rules and synthetic examples.

**Walkthrough.** Follow [one synthetic document](https://github.com/khalil-mohamed221/MediExplain/blob/main/test_set/documents/RX-008.png) through the [reader output](https://github.com/khalil-mohamed221/MediExplain/blob/main/eval/extraction/runs/v3_n8n_test/RX-008.json) and [reference fields](https://github.com/khalil-mohamed221/MediExplain/blob/main/test_set/ground_truth/RX-008.json). The project’s [saved evaluation](https://github.com/khalil-mohamed221/MediExplain/blob/main/eval/README.md) documents errors and the limits of the small synthetic sample.

## House price prediction

**Solo project.** I built preprocessing, CatBoost training, MLflow tracking and model registration, the FastAPI service and the Docker publishing workflow.

**Trace a release.** A [candidate model](https://github.com/khalil-mohamed221/mohamed-khalil-4DS1-mlops/blob/main/model_pipeline.py) with lower RMSE enters the registry. A person chooses whether to promote it. The [API](https://github.com/khalil-mohamed221/mohamed-khalil-4DS1-mlops/blob/main/app.py) loads the Production version at startup. Publishing a new container alone does not promote a new model.
