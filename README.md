# ScoutNeRV: Rapid Encoding of Grid-Based Video INRs via ScoutNet

ScoutNeRV is a fast-initialization framework for implicit neural representation (INR) based video compression. It improves upon standard HiNeRV by utilizing a content-adaptive initialization strategy, leveraging a lightweight classifier (ScoutNet) and a bank of pre-trained expert models.

## Workflow

To use ScoutNeRV, follow these three main steps:

### 1. Expert Bank Preparation
First, create the expert bank by training HiNeRV models on specific datasets (e.g., Sport, Animation, News).
1. Train your models using standard HiNeRV procedures.
2. Save the final model weights as `model.safetensors`.
3. Place these weights in the `expert-bank` directory following the domain structure:
```text
```text
ScoutNeRV-main/expert-bank/
├── Sport/
│   └── model.safetensors
├── Animation/
│   └── model.safetensors
└── News/
    └── model.safetensors
```
### 2. ScoutNet Training
Once the expert models are ready, train the ScoutNet classifier to identify the video domain.

1. Prepare your training data in the `scoutnet_dataset` directory with `train` and `val` subfolders.
2. Run the training script:
```text
bash
python decoder/train_scoutnet.py \
--data-dir ./scoutnet_dataset \
--num-domains 3 \
--epochs 20 \
--batch-size 16 \
--lr 0.001 \
--output ./decoder/scoutnet_weights.pth
```

### 3. Execution
To perform inference or fine-tuning with ScoutNeRV, use the provided `accelerate` command. The system will automatically classify the video, retrieve the appropriate expert model, and initialize the decoder.
```text
bash
model_cfg=$(cat cfgs/models/uvg-hinerv-m_1920x1080.txt)
train_cfg=$(cat cfgs/train/hinerv_1920x1080_37e_no-compress.txt)
output=Models/ScoutNeRV
dataset_dir=Datasets
dataset_name=ReadySetGo

accelerate launch --dynamo_backend=inductor --mixed_precision=fp16 hinerv_main.py \
  --dataset ${dataset_dir} \
  --dataset-name ${dataset_name} \
  --output ${output} \
  ${train_cfg} \
  ${model_cfg} \
  --batch-size 64 \
  --eval-batch-size 1 \
  --grad-accum 8 \
  --log-eval true \
  --scoutnet-weights ./decoder/scoutnet_weights.pth \
  --expert-bank-config ./decoder/bank_config.json \
  --seed 0
```

Successful initialization will output logs similar to:
`[INFO] [ScoutNet] Expert loaded: sport (confidence=0.493)`

## Requirements
- Python 3.9+
- PyTorch
- CUDA-enabled GPU (tested on RTX 3080 12GB)
- Accelerate

Install dependencies:
bash
pip install -r requirements.txt

## Citation
If you use this code, please cite:
```text
@article{scoutnerv2026,
  title={ScoutNeRV: Rapid Encoding of Grid-Based Video INRs via ScoutNet},
  author={Alizada, Naser and Baghban, Farhang and Pishkar, Hashem and Mousavi, Ali},
  journal={[Journal Name]},
  year={2026}
}

```
## License
This project is licensed under the MIT License.
