import h5py
import json

MODEL_PATH = 'toxicity.h5'

with h5py.File(MODEL_PATH, 'r') as f:
    config = f.attrs['model_config']
    if isinstance(config, bytes):
        config = config.decode('utf-8')
    config_dict = json.loads(config)
    layers = config_dict['config']['layers']
    
    for layer in layers:
        if layer.get('class_name') == 'Embedding':
            cfg = layer['config']
            vocab = cfg.get('input_dim')
            embed = cfg.get('output_dim')
            length = cfg.get('input_length')
            print("VOCAB_SIZE=" + str(vocab))
            print("EMBED_DIM=" + str(embed))
            print("INPUT_LENGTH=" + str(length))
