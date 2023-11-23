# Dataset Creation

A preliminary dataset is constructed with a different algorithm. This includes an intraday sequence, a daily sequence, and an array of constant values for each trade instance. Both sequences include the price and volume, while the intraday sequence also includes technical indicators such as the MACD and RSI.  intraday_data.py processes this dataset to create a final version and saves it as an 155GB NPZ file (while slower than feather files, NPZs allow the storage of multiple high-dimensional Numpy arrays in one location).  The module also produces smaller datasets consisting of 100,000 and 10,000 instances to accommodate faster testing of the training algorithm. 

The dataset is divided into training (80%), validation (10%), and test (10%) sets. To avoid training using future data, the entry times for all trades in the training set occur before the validation trades, which in turn occur before the test sets. During each training session, this file is loaded into memory and the arrays are wrapped by tf.data.Dataset objects using the tf.data API, which is computationally inexpensive. 

## Temporal Features

The processing of temporal features is the main task performed by intraday_data.py. In the input dataset, the timestamps are represented as 64-bit integers where the digits represent the date (YYMMDDhhmm for intraday timestamps and YYMMDD for daily ones). The modules decompose these values to produce temporal features that can be inputted directly to the models. One-hot encoding is applied to for the model to recognize certain attributes as categorical. However, due to the high memory footprint of one-hot encoded features (one dimension per value), other categorical attributes are stored as integer IDs ranging from zero to the maximum value; which are encoded during training. To preserve the ordering of timesteps, which is especially important for the transformer models, cyclical and linear encoding are applied. Cyclical encoding is used to ensure that extreme values are treated as adjacent and consists of two features – the sine and cosine components.
Below is a breakdown of the operations:
- Constants features (corresponding to the day of the trade):
    - Day of month: integer values [0, 30] for embedding.
    - Day-month (MMdd): cyclically encoded.
    - Month: one-hot encoded [0, 11].
- Daily sequence features:
    - The same as constants features, except one value per timestep.
    - Weekday: one-hot encoded [0, 4] (Monday – Friday)
- Intraday sequence features:
    - Hour-min (HHmm): linear encoding.
    - Hour-min: integer value for embedding.

Previously, the year was one-hot encoded as a daily sequence feature but was removed as it resulted in poor generalizability; likely due to the validation set encountering days that were not present during training. Additionally, the strategy ID is one-hot encoded in these modules.

## Runtime Operations

The operations in this section are performed during the course of a training session. Shuffling is performed to provide each mini-batch with instances distributed randomly across time and is performed twice. The first round involves in-place shuffling of the input Numpy arrays by generating a permutation and using indexing:
```
shuffle_indices = np.random.permutation(num_instances)
sequence[:] = sequence[shuffle_indices]
```

The same indices are used for the intraday, daily and constant sets to maintain consistency. In addition, a fixed random seed is used to obtain the same permutation across trials. The goal of the second round is to create new batches on-the-fly during each training epoch. This is done using: 

```
tf.data.Dataset.shuffle(buffer_size=num_instances/100)
```

The buffer size is set to 1% of the size of the dataset to avoid loading the full set into memory. The tradeoff of using a smaller buffer is that the batches are not truly random (i.e. instances occurring later in the dataset can never be part of the first batch). This is why the first round of shuffling is carried out, allowing the buffer to always contain evenly distributed instances.

Additionally, the dataset is batched and prefetched (but not cached, since the entire dataset fits into RAM memory). Since this study involves distributed training across multiple GPUs, the dataset is also sharded and converted to a tf.distribute.DistributedDataset.

