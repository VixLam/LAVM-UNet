# LAVM-UNet
This is the official code repository for "LAVM-UNet: a local aggregation–enhanced visual mamba network for medical image segmentation".

## Abstract
Medical image segmentation requires capturing global dependencies while pre-
serving fine-grained local structures. Conventional CNNs extract local features
effectively but struggle with long-range modeling; Vision Transformers cap-
ture global representation but are computationally intensive and less sensitive
locally. Recent Mamba-based state space models handle long sequences effi-
ciently, but their linear scanning limits spatial interactions in 2D images, resulting in weak local representation. To address these limitations, we propose two
locality-enhanced visual state space blocks to improve both local and global
feature modeling. One block employs depth-wise convolution to enhance fine-
grained feature extraction, while the other integrates window attention with
convolution to strengthen regional spatial interactions. We further introduce
an information attention fusion strategy that combines long-range dependencies
and locality-aware features, producing more comprehensive and consistent rep-
resentations. Embedding these blocks into an encoder–decoder architecture, we
develop LAVM-UNet, which progressively restores spatial details during decod-
ing. Experiments on Synapse, ISIC17, and ISIC18 datasets demonstrate that
our framework achieves competitive segmentation performance compared with
CNN-, Transformer-, and Mamba-based methods while maintaining fine-grained structural consistency, validating the effectiveness of the proposed modules and
the overall framework.

## The overall architecture
![framework](images/overstructure.png)



## Visual results on ISIC17 dataset
![framework](images/isic2017.png)

## Visual results on ISIC18 dataset
![framework](images/isic2018.png)

## Visual results on Synapse dataset
![framework](images/visual.png)


## Main Environments
```bash
conda create -n lavmunet python=3.8
conda activate lavmunet
pip install torch==1.13.0 torchvision==0.14.0 torchaudio==0.13.0 --extra-index-url https://download.pytorch.org/whl/cu117
pip install packaging
pip install timm==0.4.12
pip install pytest chardet yacs termcolor
pip install submitit tensorboardX
pip install triton==2.0.0
pip install causal_conv1d==1.0.0  # causal_conv1d-1.0.0+cu118torch1.13cxx11abiFALSE-cp38-cp38-linux_x86_64.whl
pip install mamba_ssm==1.0.1  # mmamba_ssm-1.0.1+cu118torch1.13cxx11abiFALSE-cp38-cp38-linux_x86_64.whl
pip install scikit-learn matplotlib thop h5py SimpleITK scikit-image medpy yacs
```
The .whl files of causal_conv1d and mamba_ssm could be found here. {[Baidu](https://pan.baidu.com/s/1Tibn8Xh4FMwj0ths8Ufazw?pwd=uu5k) or [GoogleDrive](https://drive.google.com/drive/folders/1ZJjc7sdyd-6KfI7c8R6rDN8bcTz3QkCx?usp=sharing)}

## Prepare the dataset

### ISIC datasets
- The ISIC17 and ISIC18 datasets, divided into a 7:3 ratio, can be found here {[Baidu](https://pan.baidu.com/s/1woXXbmL72njMrNxNsqe-7w?pwd=9mve)}. 

- After downloading the datasets, you are supposed to put them into './data/isic17/' and './data/isic18/', and the file format reference is as follows. (take the ISIC17 dataset as an example.)

- './data/isic17/'
  - train
    - images
      - .png
    - masks
      - .png
  - val
    - images
      - .png
    - masks
      - .png

### Synapse datasets

- For the Synapse dataset, can be found here {[Baidu](https://pan.baidu.com/s/12ApHVcKtM2pPTqH7bUR1QA?pwd=syih).}

- After downloading the datasets, you are supposed to put them into './data/Synapse/', and the file format reference is as follows.

- './data/Synapse/'
  - lists
    - list_Synapse
      - all.lst
      - test_vol.txt
      - train.txt
  - test_vol_h5
    - casexxxx.npy.h5
  - train_npz
    - casexxxx_slicexxx.npz

## Prepare the pre_trained weights

- The weights of the pre-trained VMamba could be downloaded from [Baidu](https://pan.baidu.com/s/1V6S6T3TOXR4ca8DcxkPnlg?pwd=b58e). After that, the pre-trained weights should be stored in './pretrained_weights/'.



## Train the LAVM-UNet
```bash
cd LAVM-UNet
python train.py  # Train and test LAVM-UNet on the ISIC17 or ISIC18 dataset.
python train_synapse.py  # Train and test LAVM-UNet on the Synapse dataset.
```

**NOTE**: If you want to use the trained checkpoint for inference testing only and save the corresponding test images, you can follow these steps:  

- **In `config_setting`**:  
   - Set the parameter `only_test_and_save_figs` to `True`.  
   - Fill in the path of the trained checkpoint in `best_ckpt_path`.  
   - Specify the save path for test images in `img_save_path`.  

- **Execute the script**:  
   After setting the above parameters, you can run `train.py`.

## Obtain the outputs
- After trianing, you could obtain the results in './results/'



## Acknowledgments

- We thank the authors of [VMUNet](https://github.com/JCruan519/VM-UNet) and [VMamba](https://github.com/MzeroMiko/VMamba) for their open-source codes.


