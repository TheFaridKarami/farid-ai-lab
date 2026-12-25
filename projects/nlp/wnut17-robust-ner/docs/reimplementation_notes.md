training:
  seeds: [13, 42, 123]     # repeated runs, to report mean and std
  recurrent:               # used by the RNN, BiLSTM, BiGRU and BiLSTM-CRF
    batch_size: 32         # sentences per update
    learning_rate: 0.001   # common starting point for Adam
    epochs: 30             # upper limit
    patience: 5            # stop after 5 epochs without better validation F1
    grad_clip: 5.0         # limits exploding gradients
  transformer:
    batch_size: 16         # should fit your 4 GB GPU at length 128
    learning_rate: 0.00003 # much smaller, to avoid wrecking pretrained weights
    epochs: 4
    weight_decay: 0.01     # regularization
    warmup_ratio: 0.1      # share of steps spent raising the learning rate