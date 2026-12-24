<div align="center">

# HiFi-CAD

**Parametric CAD Reconstruction from Multi-View Vector Drawings**

[Installation](#installation) · [Dataset](#dataset) · [Training](#training) · [Evaluation](#evaluation)

</div>

HiFi-CAD takes one or more views of a mechanical part and predicts the sequence of sketch and extrusion operations that describes its geometry. Given front, top, and right views, for example, the model predicts which curves to draw, where to place the sketch plane, and how far to extrude the sketch.

The input consists of vectorized drawing primitives. The output is a sequence of CAD commands and their quantized parameters in the [DeepCAD](https://github.com/ChrisWu1997/DeepCAD) format.

## Dataset

Download [CAD-VGDrawing](https://drive.google.com/drive/folders/1t9uO2iFh1eVDXRCKUEonKPBu8WGYA8wU?usp=sharing) from [Drawing2CAD](https://github.com/lllssc/Drawing2CAD). Extract the vectorized drawings, CAD sequences, and split file under `data/`. The [data loader](dataset/bi_sequence_dataset.py) reads the following files for an example ID of `0000/00000001`.

```text
data/
├── train_val_test_split.json
├── svg_vec/
│   └── 0000/
│       └── 00000001_merged.npy
└── cad_vec/
    └── 0000/
        └── 00000001.h5
```

- **Splits** — The JSON file maps `train`, `validation`, and `test` to lists of sample IDs without file extensions.
- **Drawings** — Each NumPy array contains four consecutive blocks of 100 rows. Each row holds a view ID, a primitive type, and eight argument slots.
- **CAD sequences** — Each HDF5 file stores a `vec` dataset with one command and 16 argument slots per row. The loader pads sequences to 60 rows with end-of-sequence tokens

To store the dataset elsewhere, pass `--data_root /path/to/data` to both scripts. For preparing drawings from your own STEP files, see [STEP2SVG-Pipeline](https://github.com/lllssc/STEP2SVG-Pipeline).

## Training

```bash
python train.py --input_option 3x --exp_name hifi_3x 
```

## Evaluation

Use the same view configuration and experiment name as the training run. To load a numbered checkpoint such as `model/ckpt_epoch100.pth`, replace `--ckpt latest` with `--ckpt 100`

```bash
python test.py --input_option 3x --exp_name hifi_3x
```

## Acknowledgments

HiFi-CAD builds on [Drawing2CAD](https://github.com/lllssc/Drawing2CAD) for paired vector drawings and CAD sequences, and on [DeepCAD](https://github.com/ChrisWu1997/DeepCAD) for the underlying CAD models and command representation.
