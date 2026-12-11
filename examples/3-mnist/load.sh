#!/usr/bin/bash

mkdir -p data/mnist && cd data/mnist
base=https://ossci-datasets.s3.amazonaws.com/mnist
for f in train-images-idx3-ubyte train-labels-idx1-ubyte \
         t10k-images-idx3-ubyte  t10k-labels-idx1-ubyte; do
    curl -O "$base/$f.gz"
done
gunzip *.gz
