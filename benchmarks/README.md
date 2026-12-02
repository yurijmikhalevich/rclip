# Benchmarks

Accuracy benchmarks for the model and the search pipeline. They are the check to run after changing
the model, its conversion, or the image preprocessing.

```bash
cargo run --release --example benchmark -- cifar100
cargo run --release --example benchmark -- imagenet
cargo run --release --example benchmark -- similarity-search
cargo run --release --example benchmark -- wide-photos
```

- `cifar100` classifies the 10,000 CIFAR-100 test images by their class names.
- `imagenet` indexes the ImageNet-1k training images and classifies them by `photo of <class description>`.
- `similarity-search` indexes the same images, searches by the first ten images of every class, and
  reports the share of the 100 best matches that belong to the class of the query image.
- `wide-photos` indexes the Open Images validation photos and searches them by the 194 queries in
  [`wide-photos.tsv`](wide-photos.tsv), reporting how often each query finds its photo among the
  best 1, 5, and 10 matches. Every photo the queries describe is at least 4:3 or 3:4. The `edge`
  queries describe things near the edges of their photos, which a square crop of the center would
  cut off; the `center` queries describe things in the center.

Several benchmarks can run at once: `benchmark imagenet similarity-search` indexes ImageNet only once.

The benchmarks use the model from rclip's data directory and read the datasets from
`benchmarks/datasets`; set `BENCHMARK_DATASET_DIR` to use another directory. `BENCHMARK_BATCH_SIZE`
changes the batch size from the default of 256.

## Datasets

- **CIFAR-100**: download the binary version from <https://www.cs.toronto.edu/~kriz/cifar.html> and
  extract it, so that the test images are at `benchmarks/datasets/cifar-100-binary/test.bin`.
- **ImageNet-1k**: accept the terms of <https://huggingface.co/datasets/ILSVRC/imagenet-1k>, log in
  with `hf auth login`, and download the training images from the dataset's last revision before it
  switched to Parquet:

  ```bash
  hf download ILSVRC/imagenet-1k classes.py data/train_images_{0..4}.tar.gz --repo-type dataset \
    --revision 4603483700ee984ea9debe3ddbfdeae86f6489eb --local-dir benchmarks/datasets/imagenet_1k
  for archive in benchmarks/datasets/imagenet_1k/data/train_images_*.tar.gz; do
    tar xzf "$archive" -C benchmarks/datasets/imagenet_1k/data
  done
  ```

- **Open Images**: download the validation photos, about 13 GB, from the dataset's public mirror and
  extract them, so that they are at `benchmarks/datasets/open_images/validation`:

  ```bash
  mkdir -p benchmarks/datasets/open_images
  curl -O https://s3.amazonaws.com/open-images-dataset/tar/validation.tar.gz
  tar xzf validation.tar.gz -C benchmarks/datasets/open_images
  ```

  Google lists the photos as licensed under CC BY 2.0.

## Results

| Benchmark | Metric | Result |
| --- | --- | --- |
| `cifar100` | top-1 accuracy | 0.8072 |
| `cifar100` | top-5 accuracy | 0.9609 |
| `imagenet` | top-1 accuracy | 0.6874 |
| `imagenet` | top-5 accuracy | 0.8958 |
| `similarity-search` | accuracy | 0.5980 |
| `wide-photos` | `edge` recall@1 / @5 / @10 | 0.2400 / 0.3333 / 0.4533 |
| `wide-photos` | `center` recall@1 / @5 / @10 | 0.5882 / 0.8655 / 0.9412 |

Measured with the ViT-B-32-256 DataComp-1B model on an M1 Max. The Python version of rclip, which
these benchmarks were ported from, scored 0.8100 and 0.9608 on CIFAR-100 and 0.6874 and 0.8959 on
ImageNet-1k. The small differences come from resizing images with `fast_image_resize` instead of
Pillow; CIFAR-100's 32x32 images, which are enlarged eightfold, show them the most.
