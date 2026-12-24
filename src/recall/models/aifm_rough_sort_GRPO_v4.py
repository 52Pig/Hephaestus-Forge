import sys  # nopep8
import os

sys.path.append(".")  # nopep8
from typing import List, Tuple
import numerous
import math
import tensorflow as tf
import tensorflow.keras as K
from numerous.layers import GPUEmbeddingOptions, DoubleHashingCompressConfig
from numerous.data import (
    ReaderConfig,
    GPUReaderOptions,
    set_reader_config,
)
from numerous.train import RunConfig, GPUOptions
from src.recall.models.contrib.utils.feature_hash import FeatureHash
from src.recall.models.contrib.utils.feature_desc import (
    FeatureSpec,
    SharedSparseFeatureSpec,
    SparseFeatureSpec,
    DenseFeatureSpec,
    get_concat_combiner,
)
from model_zoo.inputs import Inputs
from model_zoo.layers import MLP, CrossNet
from model_zoo.models import NumerousModel
from src.recall.models.pymodel.din import DINAttention
from src.recall.models.pymodel.multihead_attention import MultiheadAttention
from src.recall.models.rough_sort_cross_sample.config.aifm_rough_sort_feature_config_add_v3 import *
from src.recall.models.rough_sort_cross_sample.config.utils import *
from numerous.gpu.train.hstu import HSTUConfig, HSTU
from numerous.gpu.ops import dense_to_ragged, ragged_to_dense
from numerous.ops import MetaAttentionType

def BuildBoolMask2d(seq, name=None, keepdims=False):  # seq = [B,L,D]
    return tf.reduce_any(tf.not_equal(seq, 0.0), axis=-1, name=name, keepdims=keepdims, )  # [B,L] true=real, false=pad

@tf.custom_gradient
def swish(x):
    sigx = tf.nn.sigmoid(x)
    y = x * sigx
    def grad(dy):
        return  dy * (y + (1.-y) * sigx)
    return y, grad

class AifmRoughSort(NumerousModel):
    def __init__(
            self,
            name: str,
            tasks: List[str],
            sparse_lr: float = 0.002,
            dense_lr: float = 0.0001,
            use_int8: bool = False,
            use_double_hash: bool = False,
            user_hiddens: List[int] = None,
            item_hiddens: List[int] = None,
            expire_day: int = 60,
            skip_recover_nn: bool = False,
            recover_nn_by_name: bool = False):

        super().__init__(name, 
                         sparse_lr=sparse_lr, 
                         use_int8=use_int8, 
                         use_double_hash=use_double_hash, 
                         skip_recover_nn=skip_recover_nn,
                         recover_nn_by_name = recover_nn_by_name)
        self.losser = K.losses.BinaryCrossentropy(
            from_logits=True, reduction=K.losses.Reduction.NONE
        )
        if IS_GRPO:
            sparse_lr = sparse_lr 
            dense_lr = dense_lr 
        self.mse_losser = K.losses.MeanSquaredError(reduction=K.losses.Reduction.NONE)
        self.set_optimizer(numerous.optimizers.Adam(learning_rate=dense_lr))

        # params
        self.tasks = ["play","long_play","like"]
        self.user_hiddens = user_hiddens
        self.item_hiddens = item_hiddens
        self.dense_lr = dense_lr
        self.sparse_lr = sparse_lr
        # add metrics
        for t in self.tasks: 
            self.add_metric(
                name=f"{t}_pred_mean", metric=numerous.metrics.Mean(name=f"{t}_pred_mean")
            )
            self.add_metric(
                name=f"{t}_ref_pred_mean", metric=numerous.metrics.Mean(name=f"{t}_ref_pred_mean")
            )
            self.add_metric(
                name=f"{t}_label_mean", metric=numerous.metrics.Mean(name=f"{t}_label_mean")
            )
            self.add_metric(
                name=f"{t}_auc", metric=numerous.metrics.AUC(name=f"{t}_auc")
            )
            self.add_metric(
                name=f"{t}_gauc", metric=numerous.metrics.AUC(name=f"{t}_gauc")
            )
            self.add_metric(
                name=f"{t}_ref_auc", metric=numerous.metrics.AUC(name=f"{t}_ref_auc")
            )
            self.add_metric(
                name=f"{t}_ref_gauc", metric=numerous.metrics.AUC(name=f"{t}_ref_gauc")
            )
            
            self.add_metric(
            name=f"{t}_loss", metric=numerous.metrics.Mean(name=f"{t}_loss")
            )   
            if t in ['play', "like"]:
                self.add_metric(
                name=f"{t}_uamm_loss", metric=numerous.metrics.Mean(name=f"{t}_uamm_loss_loss")
                )
                self.add_metric(
                name=f"{t}_iamm_loss", metric=numerous.metrics.Mean(name=f"{t}_iamm_loss")
                )     
        self.add_metric(
            name=f"play_fm_loss", metric=numerous.metrics.Mean(name=f"play_fm_loss")
        )
 
        self.add_metric(
            name="total_loss", metric=numerous.metrics.Mean(name="total_loss")
        )
        self.add_metric(
            name=f"kl_loss", metric=numerous.metrics.Mean(name=f"kl_loss")
        )
 
        self.add_metric(
            name="advantage", metric=numerous.metrics.Mean(name="advantage")
        )

        # name -> keras layer
        self.layer_dict = {}

        # build mlp layers
        for task_name in self.tasks:
            self._build_mlp_layers(name=f"user_{task_name}", hiddens=user_hiddens, activation=swish, out_dim = 64)
            self._build_mlp_layers(name=f"item_{task_name}", hiddens=item_hiddens, activation=swish, out_dim = 64)
            # build embedding gateNU
            self._build_gateNU(f"user_embedding_{task_name}", 1568+96*2)
            self._build_gateNU(f"item_embedding_{task_name}", 416)
        # build embedding gateNU
        self._build_gateNU("user_embedding", 62)
        self._build_gateNU("item_embedding", 31)
        for seq in TIMEGAP_DIN_SEQS:
            name = seq[0]
            self.layer_dict[f'self_{name}_multi_attn'] = MultiheadAttention("self_" + name, head_num = 4, hidden_size = 40)
            self.layer_dict[f'target_{name}_multi_attn'] = MultiheadAttention("target_" + name,  head_num = 4, hidden_size = 24)
            self.layer_dict[f'{name}_din'] = DINAttention("din" + name)
            self.build_seq_gate(name)
            name_notime = name+"_notime"
            self.layer_dict[f'self_{name_notime}_multi_attn'] = MultiheadAttention("self_" + name_notime, head_num = 4, hidden_size = 24)
            self.layer_dict[f'target_{name_notime}_multi_attn'] = MultiheadAttention("target_" + name_notime,  head_num = 4, hidden_size = 24)
            self.layer_dict[f'{name_notime}_din'] = DINAttention("din" + name_notime)
            self.build_seq_gate(name_notime)
        self.layer_dict['long_seq_din'] = MultiheadAttention("target_" + name,  head_num = 4, hidden_size = 24)
        self.layer_dict['long_seq_din_no_time'] = MultiheadAttention("target_" + name,  head_num = 4, hidden_size = 24)
        self.hstu_len = ITEM_SEQ_LEN//5
        hstu_config = HSTUConfig(item_embedding_dim=SONG_EMB_DIM,
                                 attn_dim=SONG_EMB_DIM,  # 64
                                 num_blocks=2,
                                 num_heads=4,
                                 max_seq_len=self.hstu_len+1,
                                 enable_fused_attention=True,
                                 enable_bias=False,
                                 meta_attention_type=MetaAttentionType.SingleTargetPureAttention,
                                 num_buckets=0)
        self.hstu_model_withtime = HSTU(hstu_config)
        self.hstu_adapter = tf.keras.Sequential([
            tf.keras.layers.Dense(256, activation='relu',
                                  kernel_initializer=tf.keras.initializers.RandomNormal(stddev=1e-5),
                                  name='hstu_proj1'),
            tf.keras.layers.Dense(1568+96*2,
                                  kernel_initializer='zeros', bias_initializer='zeros', name='hstu_proj2')
        ])
        self.hstu_seq_gate = tf.keras.Sequential([
            tf.keras.layers.Dense(64, activation='relu', name='hstu_seq_gate1'),
            tf.keras.layers.Dense(1, name='hstu_seq_gate2')
        ])
        
        for layer in self.layers:
            layer.trainable = False

        self.beta = tf.Variable(0.1, trainable=False, dtype=tf.float32, name='kl_beta')
        # 新添加的MLP层（初始化为0）
        # build mlp layers
        for task_name in self.tasks:
            self._build_mlp_layers(name=f"new_user_{task_name}", hiddens=user_hiddens, activation=swish, out_dim=64, zeros_init = True)
 

        # running mode
        if self.configs["mode"] == "predict":
            self.on_predict = True
        else:
            self.on_predict = False

        # save options
        if self.skip_recover_nn: 
            recover_config = numerous.train.RecoverConfig(skip_recover_nn=True)
        elif self.recover_nn_by_name:
            recover_config = numerous.train.RecoverConfig(recover_nn_by_name=True)
        else:
            recover_config = numerous.train.RecoverConfig()
        self.set_saver(
            numerous.train.Saver(
                dumper_config=numerous.train.DumperConfig(
                    dump_policy=numerous.train.DumpPolicy.DIR,
                    dump_interval=DUMP_INTERVAL,
                    dump_type=numerous.train.DumpType.FULL,
                ),
                expire_config=numerous.train.FeatureExpireConfig(
                    expire_time=3600 * 24 * expire_day,
                ),
                recover_config = recover_config,
            )
        )
    def build_inputs(self):
        """
        warning: 该函数在父类的__init__函数中被执行，所以只能使用父类的成员变量
        """
        emb_initializer = numerous.initializers.Uniform(
            minval=-EMB_INIT_VALUE, maxval=EMB_INIT_VALUE)
        emb_optimizer = numerous.optimizers.Adam(learning_rate=self.sparse_lr)
        inputs = Inputs(optimizer=emb_optimizer,
                            initializer=emb_initializer)

        dump_dtype = numerous.float32
        if self.use_int8:
            dump_dtype = numerous.int8
        
        # u_uin has dump 106975762 keys 按照800w*2配置了
        double_hash_feats = []
        if self.use_double_hash:
            double_hash_config = DoubleHashingCompressConfig(hash_range=(1 << 23), embedding_combine_method="sum")
            double_hash_feats = [USER_ID]

        # features
        for feat_conf in FEATURE_CONFIGS:
            if feat_conf.feat_type == "sparse":
                if feat_conf.feat_name in double_hash_feats:
                    inputs.add_sparse_feature(
                        feature_name=feat_conf.feat_name,
                        slot_id=feat_conf.slot_id,
                        embedding_dim=feat_conf.dim,
                        optimizer=emb_optimizer,
                        initializer=emb_initializer,
                        combiner=feat_conf.combiner,
                        dump_dtype=dump_dtype,
                        double_hashing_config=double_hash_config,
                    )
                else:
                    inputs.add_sparse_feature(
                        feature_name=feat_conf.feat_name,
                        slot_id=feat_conf.slot_id,
                        embedding_dim=feat_conf.dim,
                        optimizer=emb_optimizer,
                        initializer=emb_initializer,
                        combiner=feat_conf.combiner,
                        dump_dtype=dump_dtype,
                    )
            elif feat_conf.feat_type == "dense":
                inputs.add_dense_feature(
                    feature_name=feat_conf.feat_name,
                    slot_id=feat_conf.slot_id,
                    lower_bound=feat_conf.lower_bound,
                    upper_bound=feat_conf.upper_bound,
                )
            elif feat_conf.feat_type == "shared_sparse":
                inputs.add_share_embedding_features(
                    feature_names=feat_conf.feat_names,
                    slot_ids=feat_conf.slot_ids,
                    embedding_dim=feat_conf.dim,
                    table_name=feat_conf.table_name,
                    lengths=feat_conf.lengths,
                    combiner=feat_conf.combiner,
                    dump_dtype=dump_dtype,
                )

        # labels
        for slot_name in LABEL_SLOTS:
            if IS_CP:
                for tind, t in enumerate(COMPRESS_PREFIX):
                    for i in range(COUNT_PER_SAMPLE):
                        inputs.add_dense_feature(
                            feature_name=f"{slot_name}_{tind * COUNT_PER_SAMPLE + i}",
                            slot_id=FeatureHash.slot_hash(t +  ("%03d" % (i+1)) + "_" + slot_name ),
                            lower_bound=1,
                            upper_bound=1,
                        )
            else:
                inputs.add_dense_feature(
                    feature_name=slot_name,
                    slot_id=FeatureHash.slot_hash(slot_name),
                    lower_bound=1,
                    upper_bound=1,
                )
        return inputs
    
    def get_cp_emb_cross(self,feature_name, is_lable = False):
        if IS_CP:
            if is_lable:
                emb_list = [self.nm_inputs[f"{feature_name}_{i}"] for i in range(TARGET_MAX_LEN)]  # cx[b,1]
                emb_concat = tf.concat(emb_list, axis=1, name=f"concat_{feature_name}") # [b,c]
                emb_flat = tf.reshape(emb_concat, [-1, 1])  # [b*c, 1]
            else:
                # 压缩模式，读取item/cross并铺平成2维
                emb_list = [self.nm_inputs[f"{feature_name}_{i}"] for i in range(TARGET_MAX_LEN)]  # cx[b,1,d]
                emb_concat = tf.concat(emb_list, axis=1, name=f"concat_{feature_name}")  # [b,c,d]
                emb_flat = flatten2d(emb_concat, name=f"flat_{feature_name}")  # [b*c,d]
            return emb_flat  # [b*c,d]
        else:
            # 正常模式，直接读
            emb = self.nm_inputs[feature_name]  # [b,d] or [b,1,d]
            if len(emb.get_shape().as_list()) == 3:
                emb = tf.reduce_sum(emb, axis=1)  # [b,1,d]->[b,d]
            return emb
    def get_label(self):
        # label logic

        duration = self.get_cp_emb_cross("duration", True)
        bs_duration = tf.reshape(duration, [-1, TARGET_MAX_LEN])
        avg_duration = tf.reduce_sum(bs_duration, axis=1, keepdims=True)/(tf.reduce_sum(tf.cast(bs_duration!=0, tf.float32), axis=1, keepdims=True) + 1e-3)
        avg_duration = tile_nd(avg_duration)
        is_like = self.get_cp_emb_cross("is_like", True) 
        aifm_playtime = self.get_cp_emb_cross("playtime", True)
        is_sample = self.get_cp_emb_cross("is_sample", True)
        complete_ratio = aifm_playtime / (duration + 1e-8)
        is_valid_sample = tf.where(is_sample==0, tf.zeros_like(aifm_playtime, tf.float32), tf.ones_like(aifm_playtime, tf.float32))
        # label: 完播0.95
        label_play = tf.cast(tf.logical_or(complete_ratio > 0.95,is_like>0), tf.float32)
        mask_play = tf.ones_like(aifm_playtime, tf.float32) * is_valid_sample
        #mask_play = tf.cast(is_sample<2, tf.float32)
        label_play = tf.cast(tf.logical_and(label_play>0, is_sample<1), tf.float32)
        weight_play = tf.ones_like(label_play, tf.float32)
        # like
        mask_like = mask_play
        label_like = tf.cast(is_like>0, tf.float32)
        
        # long_play
        mask_long_play = tf.where((mask_play > 0)&(duration > 180)&(is_sample<0), tf.ones_like(label_play, tf.float32), tf.zeros_like(label_play, tf.float32)) * is_valid_sample
        label_long_play = tf.cast(aifm_playtime>180, tf.float32)
        label_long_play = tf.cast(tf.logical_and((label_long_play>0)|(label_like>0), is_sample<0), tf.float32)
        

        return {
            "label_play":label_play,
            "mask_play":mask_play,
            "weight_play":weight_play,
            "mask_like":mask_like,
            "label_like":label_like,
            "mask_long_play":mask_long_play,
            "label_long_play":label_long_play,
            "sample":is_sample,
            "complete_ratio":complete_ratio,
            "playtime_r":aifm_playtime/avg_duration,
            "aifm_playtime":aifm_playtime
        }
    
    def build_hstu_input(self, ragged_x, seq_offsets, target_length):
        timestamps = tf.constant([[]], dtype=tf.int64, name="fake_timestamps")
        fixed_rab = tf.constant(
            [[[[]]]],
            dtype=tf.float32, name="fake_fixed_rab")
        target_item_lengths = target_length
        # tf.constant(
        #     [TARGET_MAX_LEN], dtype=tf.int64, name="fake_target_item_len")
        return {
            "token_embedding": ragged_x,
            "seq_offsets": seq_offsets,
            "timestamps": timestamps,
            "target_item_lengths": target_item_lengths,
            "fixed_rab": fixed_rab
        }

    def hstu_fn(self, inputs, training=None, mask=None):
        def last_non_zero_position(tensor):
            # 创建非零元素的掩码
            mask = tf.not_equal(tensor, 0)
            # print('mask:', mask)
            # 生成列索引，形状为 (1, seq_len)
            seq_len = tf.shape(tensor)[1]
            # print('seq_len:', seq_len)
            indices = tf.range(seq_len, dtype=tf.int64)
            # print('indices:', indices)
            # 调整索引，非零位置保留原索引，否则为0
            adjusted_indices = indices * tf.cast(mask, dtype=indices.dtype)
            # print('adjusted_indices:', adjusted_indices)
            # 沿axis=1取最大值，得到最后一个非零的位置
            last_pos = tf.reduce_max(adjusted_indices, axis=1)
            last_pos = tf.reshape(last_pos, [-1, 1]) + 1  # 将索引转换为长度
            return last_pos
         
        
        hstu_token_seq = inputs["u_comp_songs_long"]  + inputs["u_comp_timegaps_long"]
        hstu_token_gate_mask = tf.reduce_any(tf.not_equal(hstu_token_seq, 0.0), axis=-1)
        hstu_user = tf.expand_dims(inputs["u_uin_gr"], axis = 1)
        bs, l, d = hstu_token_seq.get_shape().as_list()
        hstu_token_gate_input = tf.concat([hstu_token_seq, hstu_token_seq - hstu_user, hstu_token_seq * hstu_user, tf.tile(hstu_user, [1, l, 1]) ], axis = -1)
        hstu_token_seq_gate = self.hstu_seq_gate(hstu_token_gate_input)
        hstu_token_seq_gate = tf.where(tf.expand_dims(hstu_token_gate_mask, axis = -1), hstu_token_seq_gate, -1e9)
        hstu_token_seq_gate = tf.reshape(hstu_token_seq_gate, (-1, self.hstu_len, l//self.hstu_len, 1))
        hstu_pool_gate = tf.reduce_sum(hstu_token_seq_gate, axis = -2)
        hstu_token_seq_gate = tf.nn.softmax(hstu_token_seq_gate, axis = -2)
        hstu_token_seq = tf.reshape(hstu_token_seq, (-1, self.hstu_len,  l//self.hstu_len, d))
        target_items =  tf.expand_dims(inputs["u_uin_gr"], axis = 1)
        input_cats = tf.reduce_sum(hstu_token_seq * hstu_token_seq_gate, axis = -2)
        seq_sum_tensor = tf.reduce_sum(tf.abs(input_cats), axis=2)
        user_seq_lengths = last_non_zero_position(seq_sum_tensor)  # [batch, 1]

        USE_USER_LEN = 1
        hstu_output_mask = tf.reduce_any(tf.not_equal(hstu_token_seq, 0.0), axis=-1)
        real_length = tf.reshape(user_seq_lengths, [-1])
        target_length = tf.ones_like(real_length) * USE_USER_LEN
        reverse_x = tf.concat([target_items, input_cats], axis=1)
        x = tf.reverse_sequence(
            reverse_x, real_length + USE_USER_LEN, seq_axis=1, batch_axis=0)

        hstu_input_lengths = tf.reshape(user_seq_lengths+USE_USER_LEN, [-1])
        seq_offsets = tf.concat([tf.zeros(
            (1,), dtype=tf.int64), tf.cumsum(hstu_input_lengths, axis=0)],
            axis=0,
            name="lengths_to_seq_offsets")
        ragged_hstu_in = dense_to_ragged(x, seq_offsets, self.hstu_len+USE_USER_LEN)
        ragged_hstu_out = self.hstu_model_withtime(inputs=self.build_hstu_input(ragged_hstu_in, seq_offsets, target_length),
                                          training=training)["output_embedding"]
        
        indices = seq_offsets[1:][:, tf.newaxis] - tf.range(1, 1+USE_USER_LEN, dtype=seq_offsets.dtype) 
        # 展平索引以便一次性 gather
        flat_indices = tf.reshape(indices, [-1]) 
        # tf.print('[DEBUG] tfp ragged_hstu_out shape:', ragged_hstu_out.shape)
        hstu_target_step = tf.gather(ragged_hstu_out, flat_indices)
        # tf.print('[DEBUG] tfp hstu_target_step shape:', hstu_target_step.shape)
        hstu_target_step = tf.reshape(hstu_target_step, [-1, SONG_EMB_DIM])  # [B, d]

        batch_hstu_out = ragged_to_dense(ragged_hstu_out, seq_offsets, self.hstu_len+USE_USER_LEN)[:, :self.hstu_len,:]
        ragged_hstu_history = tf.where(tf.reduce_any(hstu_output_mask, keepdims=True, axis=-1), batch_hstu_out, tf.zeros_like(batch_hstu_out, dtype = batch_hstu_out.dtype))
        batch_hstu_out = ragged_to_dense(ragged_hstu_out, seq_offsets, self.hstu_len+USE_USER_LEN)[:, :self.hstu_len,:]
        ragged_hstu_history = tf.where(tf.reduce_any(hstu_output_mask, keepdims=True, axis=-1), batch_hstu_out, tf.zeros_like(batch_hstu_out, dtype = batch_hstu_out.dtype))
        hstu_pool_gate = tf.nn.softmax(tf.squeeze(hstu_pool_gate, axis = -1), axis = -1)
        topk_values, topk_indices = tf.math.top_k(hstu_pool_gate, k=3)  # [b, k], [b, k]
        topk_features = tf.gather(ragged_hstu_history, topk_indices, batch_dims=1)  # [b, k, d]
        topk_gates = tf.expand_dims(topk_values, axis=-1)  # [b, k, 1]
        weighted_features = topk_gates * topk_features  # [b, k, d]
        hstu_hsitory_out = tf.reduce_sum(weighted_features, axis=1)  # [b, d]
        return tf.concat([hstu_target_step,hstu_hsitory_out], axis = -1)
    
    def call(self, inputs, training):
        _inputs = self.preprocess_inputs(inputs)
        inputs = dict()
        for k in _inputs.keys():
            inputs[k] = tf.stop_gradient(_inputs[k])
        self.nm_inputs = inputs
        output_dict = {"user_group": tile_nd(inputs["u_uin_f"])}
        output_dict.update(self.get_label())
        
        # get embeddings
        sparse_embs = [inputs[feat]
                       for feat in SPARSE_FEATS]  # List[(batch, D_k)]
        seq_embs = [
            tf.reduce_mean(inputs[feat], axis=1) for feat in SEQ_FEATS
        ]  # List[(batch, D_k)]
        user_epnet_inputs_list = sparse_embs + seq_embs + [inputs[USER_ID], inputs["u_uin_fm"]]
        user_epnet_inputs = K.backend.concatenate(user_epnet_inputs_list, axis=-1)
        user_embedding_gate_inputs = user_epnet_inputs
        user_embedding_layer = self._gateNU_forward("user_embedding", user_embedding_gate_inputs, user_epnet_inputs, "fieldwise", user_epnet_inputs_list, False)
        
        # amm embedding
        user_amm_embedding = inputs["u_uin_amm"]
        user_amm_embedding_like = inputs["u_uin_amm_like"]
        multi_head_input = []
        for (seq_name, seq_singer, seq_time_gap) in TIMEGAP_DIN_SEQS:
            multi_head_input.append(
                (seq_name, 
                tf.concat([user_amm_embedding,user_amm_embedding_like, inputs["u_uin_fm"]], axis =1), 
                tf.concat([inputs[seq_name], inputs[seq_singer], inputs[seq_time_gap]], axis=-1),
                tf.concat([inputs[seq_name], inputs[seq_singer]], axis=-1)) )
        multihead_outputs = []
        for (seq_name, query, key, key_notime) in multi_head_input:
             # first self attn
            muitihead_self_out = self.layer_dict[f'self_{seq_name}_multi_attn'](key, key, key, mode="self")
            target_out =  self.layer_dict[f'target_{seq_name}_multi_attn'](query, muitihead_self_out+key, muitihead_self_out+key)
            gated_target_out = self.seq_gate_forward(seq_name, target_out, tf.stop_gradient(user_epnet_inputs), training)
            seq_name_notime = seq_name+"_notime"
            muitihead_self_out_notime = self.layer_dict[f'self_{seq_name_notime}_multi_attn'](key_notime, key_notime, key_notime, mode="self")
            target_out_no_time =  self.layer_dict[f'target_{seq_name_notime}_multi_attn'](query, muitihead_self_out_notime+key_notime, muitihead_self_out_notime+key_notime)
            gated_target_out_no_time = self.seq_gate_forward(seq_name_notime, target_out_no_time, tf.stop_gradient(user_epnet_inputs), training)
            multihead_outputs.append(gated_target_out)
            multihead_outputs.append(gated_target_out_no_time)
        query = tf.concat([user_amm_embedding,user_amm_embedding_like, inputs["u_uin_fm"]], axis =1)
        long_seq = tf.concat([inputs["u_comp_songs_din"][:, 0:64], inputs["u_comp_songs_extra"]], axis = 1)  
        long_seq_gap = tf.concat([inputs["u_comp_timegaps"][:, 0:64], inputs["u_comp_timegaps_extra"]], axis = 1)       
        long_seq_din_no_time = self.layer_dict['long_seq_din_no_time'](query, long_seq, long_seq)
        long_seq_din = self.layer_dict['long_seq_din'](query, long_seq+long_seq_gap, long_seq+long_seq_gap)
        multihead_outputs.append(long_seq_din_no_time)
        multihead_outputs.append(long_seq_din)
        multihead_outputs = K.backend.concatenate(multihead_outputs, axis=1) 
        user_tower_embedding= K.backend.concatenate([user_embedding_layer, multihead_outputs], axis=1)
        user_private_feat = tf.concat([user_epnet_inputs, multihead_outputs], axis = -1)
        hstu_out = self.hstu_adapter(self.hstu_fn(inputs))

        # item tower
        item_epnet_inputs_list = [self.get_cp_emb_cross(feat) for feat in ITEM_SPARSE_FEATS] + [self.get_cp_emb_cross(id_emb) for id_emb in [ITEM_ID, "i_singer_id", "i_singer_id_fm", "i_song_id_fm"]]
        item_epnet_inputs = K.backend.concatenate(item_epnet_inputs_list, axis=-1)
        item_epnet_embedding_gate_inputs = item_epnet_inputs
        item_tower_embedding= self._gateNU_forward("item_embedding", item_epnet_embedding_gate_inputs, item_epnet_inputs, "fieldwise", item_epnet_inputs_list, False)
        item_amm_embedding = self.get_cp_emb_cross("i_song_id_amm") 
        item_amm_embedding_like = self.get_cp_emb_cross("i_song_id_amm_like") 
        # 计算logit

        for task_name in self.tasks:
            #部分task 共享顶层tower long_play 和play共享， session_sum_comp 和session_sum_comp_cnt共享
            
            user_private_embedding = self._gateNU_forward(f"user_embedding_{task_name}", user_private_feat, user_private_feat)
            user_private_embedding = user_private_embedding + hstu_out
            item_pravire_embedding = self._gateNU_forward(f"item_embedding_{task_name}", item_epnet_inputs, item_epnet_inputs)
            if task_name == "like":
                user_tower_inputs = K.backend.concatenate([user_tower_embedding, user_private_embedding, tf.stop_gradient(user_amm_embedding_like)], axis=1)
                item_tower_inputs = K.backend.concatenate([item_tower_embedding, item_pravire_embedding, tf.stop_gradient(item_amm_embedding_like)], axis=1)
            else:
                user_tower_inputs = K.backend.concatenate([user_tower_embedding, user_private_embedding, tf.stop_gradient(user_amm_embedding)], axis=1)
                item_tower_inputs = K.backend.concatenate([item_tower_embedding, item_pravire_embedding, tf.stop_gradient(item_amm_embedding)], axis=1)   

            user_tower_inputs =  tf.stop_gradient(user_tower_inputs)
            item_tower_inputs =  tf.stop_gradient(item_tower_inputs)   

            user_tower_name,item_tower_name = f"user_{task_name}", f"item_{task_name}"


            user_top_embedding = tf.stop_gradient(self._mlp_forward(user_tower_name, f"user_{task_name}", user_tower_inputs, 
                                            self.user_hiddens, training, use_renet=True)) # (batch, 64) 
            new_user_top_embedding = self._mlp_forward("new_"+user_tower_name, f"new_user_{task_name}", tf.stop_gradient(user_tower_inputs), 
                                            self.user_hiddens, training, use_renet=True)  # (batch, 64) 
            item_top_embedding = tf.stop_gradient(self._mlp_forward(item_tower_name, f"item_{task_name}", item_tower_inputs, 
                                            self.item_hiddens, training, use_renet=True)) # (batch, 64)

            new_user_top_embedding = tile_nd(new_user_top_embedding +  user_top_embedding) 
            user_top_embedding = tile_nd(user_top_embedding)
            


            output_dict[f"ref_user_top_{task_name}"] = user_top_embedding
            output_dict[f"user_top_{task_name}"] = new_user_top_embedding
            output_dict[f"ref_item_top_{task_name}"] = item_top_embedding
            output_dict[f"item_top_{task_name}"] = item_top_embedding
            # 计算logit
            task_logits = tf.reduce_sum(user_top_embedding*item_top_embedding, keepdims = True, axis =1)
            output_dict[f"ref_logit_{task_name}"] = tf.stop_gradient(task_logits)
            pred = tf.sigmoid(task_logits, name=f"ref_pred_{task_name}")
            output_dict[f"ref_pred_{task_name}"] = tf.stop_gradient(pred)

            # 计算logit
            new_task_logits = tf.reduce_sum(new_user_top_embedding*item_top_embedding, keepdims = True, axis =1)
            output_dict[f"logit_{task_name}"] = new_task_logits
            new_pred = tf.sigmoid(new_task_logits, name=f"pred_{task_name}")
            output_dict[f"pred_{task_name}"] = new_pred
        
            

            if IS_DEBUG:
                tf.cond(
                    tf.random.uniform(shape=[], minval=0.0, maxval=1.0) < 0.001,
                    lambda: tf.print(
                        task_name,
                        "item_norm:", tf.norm(item_top_embedding[:1,:], axis=1),
                        "item_norm_batch_mean:", tf.reduce_mean(tf.norm(item_top_embedding, axis=1), axis=0),
                        "ref_user_top_norm:", tf.norm(user_top_embedding[:1,:], axis=1),
                        "ref_user_top_norm_batch_mean:", tf.reduce_mean(tf.norm(user_top_embedding, axis=1), axis=0),
                        "user_top_norm:", tf.norm(new_user_top_embedding[:1,:], axis=1),
                        "user_top_norm_batch_mean:", tf.reduce_mean(tf.norm(new_user_top_embedding, axis=1), axis=0),
                        "ref_item_logit:", tf.norm(task_logits[:1,:], axis=1),
                        "ref_item_logit_mean:", tf.reduce_mean(tf.norm(task_logits, axis=1), axis=0),
                        "item_logit:", tf.norm(new_task_logits[:1,:], axis=1),
                        "item_logit_mean:", tf.reduce_mean(tf.norm(new_task_logits, axis=1), axis=0),
                    ),
                    lambda: tf.print()  # 不打印
                )
        return output_dict


    def calculate_k3_kl_divergence(self, current_scores, ref_scores, mask):
        """
        计算 K3 估计器: E_{a~π_θ} [ r(a) - log(r(a)) - 1 ]
        其中 r(a) =  π_ref(a|s)/π_θ(a|s)
        """
        # 计算概率分布
        current_probs_with_norm = current_scores #tf.nn.softmax(current_scores, axis=-1)  # [batch_size, 5]
        ref_probs_with_norm = ref_scores #tf.nn.softmax(ref_scores, axis=-1)  # [batch_size, 5]

        # 计算概率比 r(a) = π_ref(a|s) / π_θ(a|s) 
        ratio = ref_probs_with_norm / (current_probs_with_norm + 1e-10)  # [batch_size, 5]
        ratio = tf.clip_by_value(ratio, 0.1, 10.0)
        # 计算每个动作的 k3 值: r(a) - log(r(a)) - 1
        k3_per_action = ratio - tf.math.log(ratio + 1e-10) - 1.0  # [batch_size, 5]
        # 计算每个batch的有效奖励数量
        k3_kl = tf.where(mask, k3_per_action, 0.0)# [batch_size, 1]
        # tf.print("mask", mask, "ratio:", ratio, "k3_per_action:", k3_per_action, "current_probs_with_norm:", current_probs_with_norm, "ref_probs_with_norm:", ref_probs_with_norm, "current_scores", current_scores, "ref_scores", ref_scores, summarize = -1)
        return k3_kl
    def batch_grpo_loss(self, labels, model_outputs, training=False):
        """
        返回每个 session 组内平均损失的 GRPO 损失函数
        :model_outputs: 模型输出字典
        :param mask: 有效歌曲掩码 [batch_size*5] (1=有效, 0=填充)
        :return: 每个 session 的组内平均损失 [batch_size, 1]
        """ 
        # 超参数设置
        CLIP_EPSILON = 0.2  # PPO clip 参数
        BETA_INIT = 0.1  # KL 散度惩罚系数初始值
        TARGET_KL = 0.01  # 目标KL散度值
        BETA_ADJUST_FACTOR = 1.5  # β调整因子
        MIN_BETA = 1e-4  # 最小β值
        MAX_BETA = 10.0  # 最大β值
        
        # 获取模型输出 [batch_size, 5]
        scores = tf.reshape((1*model_outputs["pred_play"] + 1) * (1+15*model_outputs["pred_like"]) * (1+0.2*model_outputs["pred_long_play"]), [-1, TARGET_MAX_LEN]) 
        ref_scores = tf.reshape((1*model_outputs["ref_pred_play"] + 1) * (1+15*model_outputs["ref_pred_like"]) * (1+0.2*model_outputs["ref_pred_long_play"]), [-1, TARGET_MAX_LEN]) 
        # tf.print("model_outputs",model_outputs)
        # 计算每个歌曲的回报值 [batch_size, 5]
        like_label = tf.reshape(labels["label_like"], [-1, TARGET_MAX_LEN]) 
        
        play_label = tf.reshape(tf.where(labels["aifm_playtime"] > 15, labels["playtime_r"], -1/(tf.math.abs(labels["aifm_playtime"])+1.0)), [-1, TARGET_MAX_LEN])
        play_label = tf.clip_by_value(play_label, -1.0, 1.0)
        play_label = tf.where((like_label>0)&(play_label<0), tf.zeros_like(play_label), play_label)
        rewards = play_label + like_label
        mask = tf.reshape(labels["mask_play"], [-1, TARGET_MAX_LEN])  
        # tf.print("mask", mask, "aifm_playtime:", labels["aifm_playtime"],
        #          "playtime_r:", labels["playtime_r"],
        #           "like_label:", like_label, summarize = -1
        #         )
        scores = tf.where(mask > 0.5, scores, 1)  # 只对mask=1的位置计算
        ref_scores = tf.where(mask > 0.5, ref_scores, 1)  # 只对mask=1的位置计算
        # 计算概率比 r_t(θ) = π_θ(a|s) / π_old(a|s)
        current_probs = scores #tf.nn.softmax(scores, axis=-1)  # [batch_size, 5]
        old_probs = ref_scores #tf.nn.softmax(ref_scores, axis=-1)  # [batch_size, 5]
        
        # 计算概率比 r_t(θ)，只对mask=1的位置计算
        ratio = tf.where(mask > 0.5, current_probs / (old_probs + 1e-10), 0.0)
        
        # 计算优势函数 A_t = (R_t - mean(R_t)) / std(R_t)，只在mask=1的位置计算
        advantages, mean_reward, std_reward = self.calculate_normalized_advantages(rewards, mask)
        


        # PPO Clip 部分: min( r_t(θ) * A_t, clip(r_t(θ), 1-ε, 1+ε) * A_t )
        clipped_ratio = tf.clip_by_value(ratio, 1.0 - CLIP_EPSILON, 1.0 + CLIP_EPSILON)
        
        # 计算两种策略目标，只在mask=1的位置计算
        policy_loss1 = tf.where(mask > 0.5, ratio * advantages, 0.0)
        policy_loss2 = tf.where(mask > 0.5, clipped_ratio * advantages, 0.0)
        
        # 取最小值，确保保守更新
        policy_loss = -tf.reduce_min(tf.stack([policy_loss1, policy_loss2], axis=-1), axis=-1)
        # 应用掩码，只计算有效歌曲的损失
        masked_p_loss = tf.where(mask > 0.5, policy_loss, 0.0)
        # 计算 K3 KL 散度估计器，只在mask=1的位置计算
        kl = 0
        for task_name in self.tasks:
            task_pred_score = tf.reshape(model_outputs["pred_"+task_name], [-1, TARGET_MAX_LEN])
            task_ref_score = tf.reshape(model_outputs["ref_pred_"+task_name], [-1, TARGET_MAX_LEN])
            kl += self.calculate_k3_kl_divergence(task_pred_score, task_ref_score, mask>0.5)  # [batch_size, 5]
            if IS_DEBUG:
                tf.cond(
                    tf.random.uniform(shape=[], minval=0.0, maxval=1.0) < 0.001,
                    lambda: tf.print(
                        task_name,
                        "scores:", tf.reduce_mean(scores),
                        "ref_scores:", tf.reduce_mean(ref_scores),
                        "task_pred_score:", tf.reduce_mean(task_pred_score),
                        "task_ref_score:", tf.reduce_mean(task_ref_score),
                        "ratio:", tf.reduce_mean(ratio),  
                        "rewards:", tf.reduce_mean(rewards),  
                        "mean_reward:", tf.reduce_mean(mean_reward),
                        "std_reward:", tf.reduce_mean(std_reward),
                        "advantages:", tf.reduce_mean(advantages),  
                        "masked_p_loss:", tf.reduce_mean(masked_p_loss),
                        "kl:", tf.reduce_mean(kl),
                        "a_sample--------------------",
                        "scores:", scores[0,:],
                        "ref_scores:", ref_scores[0,:],
                        "task_pred_score:", task_pred_score[0,:],
                        "task_ref_score:", task_ref_score[0,:],
                        "ratio:", ratio[0,:],  
                        "rewards:", rewards[0,:],  
                        "mean_reward:", mean_reward[0,:],
                        "std_reward:", std_reward[0,:],
                        "advantages:", advantages[0,:],  
                        "masked_p_loss:", masked_p_loss[0,:],
                        "kl:", kl[0,:],
                    ),
                    lambda: tf.print()  # 不打印
                )
        
        valid_kl = tf.boolean_mask(kl, mask > 0.5)  
        if tf.size(valid_kl) > 0:
            avg_kl = tf.reduce_mean(valid_kl)
            
            # 根据平均KL散度动态调整β
            # 如果平均KL散度大于目标值，增加β以加强惩罚
            # 如果平均KL散度小于目标值，减少β以减弱惩罚
            if avg_kl > TARGET_KL:
                # KL散度太大，需要加强惩罚
                new_beta = self.beta * BETA_ADJUST_FACTOR
            else:
                # KL散度太小，可以减弱惩罚
                new_beta = self.beta / BETA_ADJUST_FACTOR
            
            # 确保β在合理范围内
            new_beta = tf.clip_by_value(new_beta, MIN_BETA, MAX_BETA)
            
            # 更新β值
            self.beta.assign(new_beta)
        

        masked_kl_loss = tf.where(mask > 0.5, self.beta*kl, 0.0)
        # # 计算每个session的平均损失 [batch_size, 1]
        # valid_items_per_session = tf.reduce_sum(mask, axis=1, keepdims=True)
        # valid_items_per_session = tf.maximum(valid_items_per_session, 1.0)  # 防止除零
        
        # session_avg_policy_loss = tf.reduce_sum(masked_p_loss, axis=1, keepdims=True) / valid_items_per_session
        # session_avg_kl =  tf.reduce_sum(masked_kl_loss, axis=1, keepdims=True) / valid_items_per_session


        # tf.print("mask", mask, "rewards:", rewards,
        #          "advantages:", advantages, "policy_loss1", policy_loss1, "policy_loss2", policy_loss2, "policy_loss", policy_loss,
        #           "kl:",  kl, "masked_p_loss", masked_p_loss, "masked_kl_loss",masked_kl_loss,summarize = -1
        #         )
        return masked_p_loss, masked_kl_loss

    def calculate_normalized_advantages(self, rewards, mask):
        """
        计算归一化的优势函数: 
            当有效数量>1时，A_t = (R_t - mean(R_t)) / std(R_t)
            当有效数量<=1时，A_t = R_t   （即不进行归一化，直接使用原始奖励）
        只在mask=1的位置计算，按batch维度单独归一化
        rewards: [batch_size, 5]
        mask: [batch_size, 5]
        """
        # 将mask转换为bool类型
        valid_mask = mask > 0.5
        
        # 计算每个batch的有效奖励数量
        valid_count = tf.reduce_sum(tf.cast(valid_mask, tf.float32), axis=1, keepdims=True)  # [batch_size, 1]
        
        # 计算每个batch的有效奖励总和
        reward_sum = tf.reduce_sum(tf.where(valid_mask, rewards, 0.0), axis=1, keepdims=True)  # [batch_size, 1]
        
        # 计算每个batch的有效奖励均值
        mean_reward = reward_sum / tf.maximum(valid_count, 1.0)  # [batch_size, 1]
        
        # 计算每个batch的有效奖励方差
        squared_diff = tf.where(
            valid_mask, 
            tf.square(rewards - mean_reward), 
            0.0
        )  # [batch_size, 5]
        
        variance = tf.reduce_sum(squared_diff, axis=1, keepdims=True) / tf.maximum(valid_count, 1.0)  # [batch_size, 1]
        
        # 计算标准差
        std_reward = tf.sqrt(variance + 1e-8)  # [batch_size, 1]
        
        # 计算归一化优势函数（用于valid_count>1的情况）
        normalized_advantages = (rewards - mean_reward) / std_reward  # [batch_size, 5]
        
        # 当valid_count>1时使用归一化优势，否则使用原始奖励
        # 注意：这里我们使用valid_count>1的条件，对于valid_count<=1的情况，使用rewards
        advantages = tf.where(
            tf.broadcast_to(valid_count > 1, tf.shape(normalized_advantages)),
            normalized_advantages,
            rewards
        )
        
        # 只在mask=1的位置保留优势值，其他位置置0
        advantages = tf.where(valid_mask, advantages, 0.0)
        
        return advantages, mean_reward, std_reward
    def compute_loss(self, labels, model_outputs, weights, training):
        total_loss = 0.0
        if IS_GRPO:
            session_avg_policy_loss, session_avg_kl = self.batch_grpo_loss(model_outputs, model_outputs, training = training)
            total_loss += tf.reshape(session_avg_policy_loss + session_avg_kl, [-1,1])
        user_group = model_outputs["user_group"]
        for name in self.tasks:
            labels = model_outputs[f"label_{name}"]
            preds = model_outputs[f"pred_{name}"]
            logits = model_outputs[f"logit_{name}"]

            ref_preds = model_outputs[f"ref_pred_{name}"]
            task_masks = tf.cast(model_outputs[f"mask_{name}"], tf.float32)
            masks = tf.cast(task_masks>0, tf.float32)
            if f"weight_{name}" not in model_outputs:
                sample_weights = tf.ones_like(labels)
            else:
                sample_weights = model_outputs[f"weight_{name}"]
            masks = tf.cast(task_masks>0, tf.float32)
            if name == "session_comp_cnt":
                loss = tf.expand_dims(self.mse_losser(y_true=labels, y_pred=logits), axis=1)
            else:
                loss = tf.expand_dims(self.losser(y_true=labels, y_pred=logits), axis=1)
            loss = tf.multiply(loss, masks)
            loss *= sample_weights
            total_loss += 0*loss

            # 计算各自样本空间中的指标
            group_masks = tf.squeeze(tf.logical_and(user_group < 1e10, masks > 0), axis=1)
            label_masks = tf.squeeze(masks > 0, axis=1)
            mask_labels = tf.boolean_mask(labels, label_masks)
            mask_preds = tf.boolean_mask(preds, label_masks) 
            mask_ref_preds = tf.boolean_mask(ref_preds, label_masks) 
            self.get_metric(f"{name}_label_mean").update_state(mask_labels)
            self.get_metric(f"{name}_pred_mean").update_state(mask_preds)
            self.get_metric(f"{name}_auc").update_state(mask_labels, mask_preds)
            self.get_metric(f"{name}_ref_pred_mean").update_state(mask_ref_preds)
            self.get_metric(f"{name}_ref_auc").update_state(mask_labels, mask_ref_preds)
            # gauc限制在精度范围内的group
            mask_labels = tf.boolean_mask(labels, group_masks)
            mask_preds = tf.boolean_mask(preds, group_masks)
            mask_ref_preds = tf.boolean_mask(ref_preds, group_masks) 
            mask_user_group = tf.boolean_mask(user_group, group_masks)
            self.get_metric(f"{name}_gauc").update_state(mask_labels, mask_preds, group_id=mask_user_group)
            self.get_metric(f"{name}_ref_gauc").update_state(mask_labels, mask_ref_preds, group_id=mask_user_group)
        if IS_GRPO:
            self.get_metric("advantage").update_state(session_avg_policy_loss)
            self.get_metric("kl_loss").update_state(session_avg_kl)
        self.get_metric("total_loss").update_state(total_loss)

        # tf.print("session_avg_policy_loss:", tf.reduce_mean(session_avg_policy_loss),
        #          "kl_loss:", tf.reduce_mean(session_avg_kl),
        #          "total_loss:", tf.reduce_mean(total_loss),
        #         )
        return total_loss
    
    def build_seq_gate(self, name):
        self.layer_dict[f"{name}_seq_gate"] = tf.keras.layers.Dense(
                    1, activation=tf.nn.sigmoid, name=f"{name}_seq_gate"
                )
        self.layer_dict[f"{name}_seq_gate_bn"] = tf.keras.layers.BatchNormalization(momentum=0.995)
    def seq_gate_forward(self, name, x, gate_input, training = False):
        x = self.layer_dict[f"{name}_seq_gate_bn"](x, training=training)
        return x * self.layer_dict[f"{name}_seq_gate"](gate_input)

    def _build_mlp_layers(self, name, hiddens, out_dim, activation = tf.nn.relu, out_activation = None, zeros_init = False):
        for layer_index, num_units in enumerate(hiddens):
            dense_layer_name = f"{name}_new_mlp_layer_{layer_index}"
            self.layer_dict[dense_layer_name] = tf.keras.layers.Dense(
                num_units, activation=activation, name=dense_layer_name
            )
            # bn_layer_name = f"{name}_batchnorm_{layer_index}"
            # self.layer_dict[bn_layer_name] = tf.keras.layers.BatchNormalization(
            #     momentum=0.995
            # )
        output_layer_name = f"{name}_new_mlp_output_layer"
        if zeros_init:
            self.layer_dict[output_layer_name] = tf.keras.layers.Dense(
                out_dim, name=output_layer_name, activation = out_activation, kernel_initializer='zeros', bias_initializer='zeros'
            ) 
        else:
            self.layer_dict[output_layer_name] = tf.keras.layers.Dense(
                out_dim, name=output_layer_name, activation = out_activation
            )



    def _mlp_forward(self, name, output_name, tower_input, task_hiddens, training, use_renet = False):
        mlp_output = tower_input
        mlp_output_list = [tower_input]
        for layer_index in range(len(task_hiddens)):
            dense_layer_name = f"{name}_new_mlp_layer_{layer_index}"
            mlp_output = self.layer_dict[dense_layer_name](mlp_output)
            mlp_output_list.append(mlp_output)
        output_layer_name = f"{output_name}_new_mlp_output_layer"
        if use_renet:
            mlp_output = tf.concat(mlp_output_list,axis =1)
        mlp_output = self.layer_dict[output_layer_name](mlp_output)
        tower_logits = tf.identity(mlp_output, name=f"{output_name}_mlp_output")
        return tower_logits
    def _attention_forward(self, inputs, mask,use_scale = True,return_weight = False, top_k = None):
        #q [batch,1,dim] k [batch,len,dim] v [batch,len,dim]
        q, k, v = inputs
        if len(q.get_shape().as_list()) == 2:
            q = tf.expand_dims(q, 1)
        if use_scale:
            feature_dim = k.get_shape().as_list()[-1]
            scale = math.sqrt(feature_dim)
            scores = tf.matmul(q, k, transpose_b=True) / scale  #[batch,1,len]
        else:
            scores = tf.matmul(q, k, transpose_b=True)
        if mask is not None:
            mask = tf.expand_dims(mask, 1)
            scores = tf.where(mask,scores,-1e9)
        if top_k is not None:
            # 获取top-k分数和索引
            _, top_k_indices = tf.math.top_k(scores, k=top_k)
            
            # 创建top-k mask
            seq_len = tf.shape(scores)[-1]
            top_k_mask = tf.one_hot(top_k_indices, depth=seq_len, axis=-1)
            top_k_mask = tf.reduce_sum(top_k_mask, axis=-2)  # [batch, 1, len]
            
            # 应用top-k mask
            scores = tf.where(tf.cast(top_k_mask, tf.bool), scores, -1e9)

        distribution = tf.nn.softmax(scores)
        attn_output = tf.matmul(distribution, v) #[batch,1,len] [batch,len,dim]=>[batch,1,dim]
        attn_output = tf.squeeze(attn_output, axis=1)
        if return_weight:
            weight = tf.squeeze(distribution, axis=1) #[batch,len]
            return [attn_output,weight]
        return attn_output
    
    def _build_gate(self, name, hiddens, out_dim):
        for layer_index, num_units in enumerate(hiddens):
            dense_layer_name = f"{name}_gate_layer_{layer_index}"
            self.layer_dict[dense_layer_name] = tf.keras.layers.Dense(
                num_units, activation=tf.nn.relu, name=dense_layer_name
            )
        output_layer_name = f"{name}_gate_output_layer"
        self.layer_dict[output_layer_name] = tf.keras.layers.Dense(
            out_dim, kernel_initializer='zeros', bias_initializer=tf.constant_initializer([5.0] + [0.0] * (out_dim - 1)), activation=tf.nn.softmax, name=output_layer_name
        )

    def _gate_forward(self, name, gate_input, embedding_list):
        for layer_index in range(len(self.gate_hiddens)):
            dense_layer_name = f"{name}_gate_layer_{layer_index}".format(
                name, layer_index
            )
            gate_input = self.layer_dict[dense_layer_name](gate_input)
        output_layer_name = f"{name}_gate_output_layer"
        gate_output = self.layer_dict[output_layer_name](gate_input)
        gate_weights = tf.expand_dims(gate_output, axis=2) 
        embedding_layer = tf.stack(embedding_list, axis=1)
        embedding_weighted = tf.multiply(embedding_layer, gate_weights)
        embedding_weighted = tf.reduce_sum(embedding_weighted, axis=1) 
        return embedding_weighted, gate_output

    def _fm_forward(self, name, user_input, item_inputs):
        result = []
        for item in item_inputs:
            result.append(
                tf.reduce_sum(user_input * item, keepdims=True, axis=1) )
        result = tf.add_n(result, name = f"fm_{name}")
        #result = sigmoid(result)
        return result

    def _build_gateNU(self, name, hidden_units):
        # fieldwise hidden_units=column num; 
        # bitwise hidden_units=output layer shape[1]
        gateNU_l1_name = f"{name}_gateNU_layer1"
        self.layer_dict[gateNU_l1_name] = tf.keras.layers.Dense(hidden_units, activation=tf.nn.relu, name=gateNU_l1_name)
        gateNU_l2_name = f"{name}_gateNU_layer2"
        self.layer_dict[gateNU_l2_name] = tf.keras.layers.Dense(hidden_units, activation=tf.nn.sigmoid, name=gateNU_l2_name)

    def _gateNU_forward(self, name, gate_input, embedding_layer, method="bitwise", embedding_list=[], stop_gradient=True):
        # fieldwise 需填充embedding list
        # bitwise 填充embedding_layer
        if stop_gradient:
            gateNU_output = tf.stop_gradient(gate_input)
        else:
            gateNU_output = gate_input
        gateNU_l1_name = f"{name}_gateNU_layer1"
        gateNU_output = self.layer_dict[gateNU_l1_name](gateNU_output)
        gateNU_l2_name = f"{name}_gateNU_layer2"
        gateNU_output = self.layer_dict[gateNU_l2_name](gateNU_output)
        if method == "fieldwise":
            # gateNU_output = tf.expand_dims(gateNU_output, axis=-1) #(?,all_feature_num,1)
            field_nums = len(embedding_list)
            slot_gate = tf.split(gateNU_output, field_nums, 1)
            # print("[DEBUG] embedding_list len",len(embedding_list))
            # print("[DEBUG] slot_gate len",len(slot_gate))
            weighted_output_layer = tf.concat(list(map(lambda x, y : x * y * 2, embedding_list, slot_gate)), axis = -1)
        else:
            weighted_output_layer = embedding_layer * gateNU_output * 2
        # print("[DEBUG] weighted_output_layer: ", weighted_output_layer.get_shape())
        return weighted_output_layer    


if IS_LOCAL:
    numerous.cluster.start(
        numerous.cluster.get_cluster_config(
            run_mode=numerous.cluster.RunMode.LOCAL)
    )
else:
    numerous.cluster.start(
        numerous.cluster.get_cluster_config(
            run_mode=numerous.cluster.RunMode.CLUSTER)
    )
    

with numerous.distribute.get_strategy().scope():
    model = AifmRoughSort(
        name=MODEL_NAME,
        tasks=TASKS,
        user_hiddens=USER_HIDDENS, 
        item_hiddens=ITEM_HIDDENS,
        sparse_lr=SPARSE_LR,
        dense_lr=DENSE_LR,
        use_int8=USE_INT8,
        use_double_hash=USE_DOUBLE_HASH,
        expire_day=EXPIRE_DAY,
        skip_recover_nn=SKIP_RECOVER_NN,
        recover_nn_by_name = RECOVER_NN_BY_NAME
    )
    from config.gpu_config import build_gpu_conf    
    from aifm_rough_sort_end2end_dcn_v3_ref import AifmRoughSortRef
    # print("[DEBUG] use single path config!")
    GPU_CONFIG = build_gpu_conf()
    model.init_by_run_config(RunConfig(GPU_CONFIG))
    model.run()
numerous.cluster.stop()
