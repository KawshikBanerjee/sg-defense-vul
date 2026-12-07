# CS 537A Class Project: Scene Graphs — Defense or Vulnerability?

We test whether adding a robust scene graph generator (HiKER-SGG) to an LVLM (LLaVA-1.5-7B) reduces its vulnerability to L∞ PGD attacks (ε = 4/255) on GQA object and relation questions. The base LLaVA encoder and three adversarially fine-tuned encoders (SLADE, TeCoA, FARE) are each evaluated with no scene graph, a predicted scene graph, a scene graph from the clean image, and the ground-truth scene graph.

## Notebooks

| Notebook                      | Runs                                                                                                                   |
| ----------------------------- | ---------------------------------------------------------------------------------------------------------------------- |
| `slade-hiker-test.ipynb`      | LLaVA and SLADE, clean and attacked. Freezes the HiKER-SGG release and caches clean-image scene graphs. **Run first.** |
| `tecoa-fare-hiker-test.ipynb` | TeCoA and FARE (`chs20/tecoa4-clip`, `chs20/fare4-clip`), clean and attacked. Reuses the release and cache.            |

## Expected layout

Run the notebooks from a subfolder of the project root (they use `ROOT = ".."`).

```
<root>/
├── cache/gqa_cache/    # val_balanced_questions.json, val_sceneGraphs.json, images/
├── data/VG/            # image_data.json, VG-SGG.h5, VG-SGG-dicts.json
├── hikersgg/           # HiKER-SGG code, checkpoints/, conf_mats/; release/ is written here
└── output/
    ├── slade_clip_vit_l14_eps4.pth   # our SLADE vision encoder
    └── sgg/                          # results (JSONL) and scene-graph caches
```

## Notes

- To train HiKER-SGG from scratch, you can run the notebooks inside `/hikersgg` step by step; or follow instructions from [Original HiKER-SGG repository](https://github.com/zhangce01/HiKER-SGG).
- Reported results use only GQA images in HiKER-SGG's VG150 test split (2,762 images, ≈20.2K questions). The summary tables at the end of each notebook give these numbers.
- Runs resume after interruption (`RESUME = True`). Set `MAX_IMAGES` to a small number for a smoke test.
- Tested with Python 3.12, PyTorch 2.12 and CUDA 13.3.
