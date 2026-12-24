#!/usr/bin/env python3
# -*- coding: utf-8 -*-

""""

AifmMtlRankLongSeqV0.py
[OLD baseline]

AifmMtlRankMLAv0_clean_v1_cp.py
[NEW baseline]

AifmMtlRankLongSeqV2_cp.py
add table name
add longseq to dislike
del u_appinstalllist,u_query_songs,u_query_singers

AifmMtlRankLongSeqV2.py
combine pointwise + listwise

AifmMtlRankLongSeqV2_sf_v0.py
add dense sideinfo

AifmMtlRankLongSeqV2_sf_v1.py
add sparse sideinfo

AifmMtlRankLongSeqV2_sf_v2.py
concat to kv

AifmMtlRank1SlotBase.py
slot++ -> 1slot

AifmFavRank1SlotBase.py
slot++ -> 1slot


"""
from common_v3.utils import *
from common_v3.networks import *
from common_v3.feature_spec_aifm import *
import numerous
from numerous.gpu.train.hstu import HSTUConfig, HSTU
from numerous.gpu.ops import dense_to_ragged, ragged_to_dense
from numerous.ops import MetaAttentionType
#################构建计算图#########################

SEQLEN = {  # target attention 序列长度
    "seq_lis": 100,
    "seq_lis_singerid": 100,
    "seq_lis_timegap": 100,

    "seq_fav": 100,
    "seq_fav_singerid": 100,
    "seq_fav_timegap": 100,

    "seq_self": 100,
    "seq_self_singerid": 100,
    "seq_self_timegap": 100,

    "seq_cut": 32,
    "seq_cut_singerid": 32,
    "seq_cut_timegap": 32,

    "seq_dust": 32,
    "seq_dust_singerid": 32,
    "seq_dust_timegap": 32,

    "seq_lis_list_aifm": 100,
    "seq_lis_list_aifm_singerid": 100,
    "seq_lis_list_aifm_timegap": 100,

    "seq_cut_list_aifm": 32,
    "seq_cut_list_aifm_singerid": 32,
    "seq_cut_list_aifm_timegap": 32,

    "user_profile_song_id": 64,
    "user_profile_singer_id": 64,
    "user_profile_language_id": 3,
    "user_profile_genre_id": 10,

    "u_comp_long_top": 100,
    "u_comp_long_top_singer": 100,
    "u_comp_long_top_cnt": 100,

    "playlongseq": 64,
    "favlongseq": 64,
    "selflongseq": 64,
    "u_i_comp_songs_timegap": 64,
    "u_i_favo_songs_timegap": 64,
    "u_i_self_songs_timegap": 64,

    "u_query_songs": 32,
    "u_query_singers": 32,
    "u_appinstalllist": 32,
    "i_lan_genres": 5,
    "i_frule_id_list": 10,

    "u_comp_songs_long": ITEM_SEQ_LEN,
    "u_comp_timegaps_long": ITEM_SEQ_LEN,
}

TASKS = ["like", ]
DELETE_TASKS = []
LABELS = [
    "duration"
    , "playtime", 
    # "sum_playtime",
    # "is_like", "is_dislike", "is_favor", "is_unfavor", "is_del",
    # "is_share", "is_add_like", "is_download", "is_comment",
    # "domain_f", "hash_uin",
    "is_like", "is_share", "is_add_like", "is_favor", "hash_uin",
]

dense_features = [
    # "u_comp_sideinfos_long",
    # "u_hour_f",
]

query_feats = [
    "uin", "songid", "singerid",
]

user_sparse_feats = [
    "age",
    "sex",
    "education",
    "city_level",
    "ostype",
    "tHour",
    "needNum",
    "tWday",

    "u_comp_len",
    "u_comp_30_len",
    "u_favo_len",
    "u_favo_30_len",
    "u_cutt_len",
    "u_cutt_30_len",
    "u_ulik_len",
    "u_ulik_30_len",

    "u_log_days",
    "u_col_gq_cnt",
    "u_share_gq_cnt",
    "u_tgsq_cnt",
    "u_play_cnt",
    "u_bd_play_cnt",
    "u_wifi_play_cnt",
    "u_gnet_play_cnt",

    "u_phonebrand",
    "u_phonemodel",
    "u_phoneprice",
    "u_ninecrowd",
    "u_lifestatus",
    "u_industry",
    "u_occupation",

    "u_ispid",
    "u_countryid",
    "u_provinceid",
    "u_cityid",
    "u_network",
]
user_sparse_feats = [x.lower() for x in user_sparse_feats]

item_sparse_feats = [
    "language",
    "public_year",
    "version",
    "genre",
    "area",
    "singerid",
    "albumid",
    "grade",
    "singer_type",
    "album_type",

    "i_stopic",
    "i_iscover",
    "i_islongtail",
    "i_longtailtag",
    "i_isnew",

    "fupload_date_cnt",
    "favor_cnt",
    "full_play_cnt",
    "search_cnt1",
    "share_cnt",
    "favor_score",
    "full_play_score",
    "play_cnt",
    "play_cnt_score",
    "young_score",
    "basic_score",
    "useract_score",
    "search_increase_score",
]

cross_sparse_feats = [
    "u_i_song_ll_comp_num",
    "u_i_song_ll_cutt_num",
    "u_i_singer_ll_comp_num",
    "u_i_singer_ll_cutt_num",
    "u_i_song_ll7d_comp_num",
    "u_i_song_ll7d_cutt_num",
    "u_i_singer_ll7d_comp_num",
    "u_i_singer_ll7d_cutt_num",
    "u_i_song_ll30d_comp_num",
    "u_i_song_ll30d_cutt_num",
    "u_i_singer_ll30d_comp_num",
    "u_i_singer_ll30d_cutt_num",
    "u_i_song_ll_comp_lastday",
    "u_i_song_ll_cutt_lastday",
    "u_i_singer_ll_comp_lastday",
    "u_i_singer_ll_cutt_lastday",
    "u_i_singer_in_ulik",
    "u_i_singer_in_favo",
    "u_i_singer_in_self",
    "u_i_singer_favo_num",
]

cartesian_sparse_feats = [
    "uin_singerid",
    "sex_singerid",
    "age_singerid",
    "city_singerid",
    "hour_singerid",
    "sex_songid",
    "age_songid",
    "city_songid",
    "hour_songid",
    "uin_singer_type",
    "uin_language_genre",
    "uin_i_iscover",
    "ostype_songid",
    "ostype_singerid",
]

DELETE_SEQS = []
pool_tracks = [
    "seq_lis", "seq_fav", "seq_self", "seq_cut", "seq_dust", "u_query_songs",
    "seq_lis_list_aifm", "seq_cut_list_aifm", "user_profile_song_id", "u_comp_long_top",
    "playlongseq", "favlongseq", "selflongseq",
]
pool_singers = [
    "seq_lis_singerid", "seq_fav_singerid", "seq_cut_singerid", "seq_dust_singerid", "seq_self_singerid",
    "seq_lis_list_aifm_singerid", "seq_cut_list_aifm_singerid",
    "user_profile_singer_id", "u_query_singers", "u_comp_long_top_singer",
]
pool_others = [
    "user_profile_language_id", "user_profile_genre_id",
    "u_appinstalllist", "i_lan_genres", "i_frule_id_list",
]

ATTN_SONGS = [
    "seq_lis", "seq_fav", "seq_self", "seq_cut", "seq_dust",
    "seq_lis_list_aifm", "seq_cut_list_aifm", "u_comp_long_top",
    "playlongseq", "favlongseq", "selflongseq", "user_profile_song_id", "u_comp_songs_long", 
]

ATTN_SINGERS = [
    "seq_lis_singerid", "seq_fav_singerid", "seq_cut_singerid", "seq_dust_singerid", "seq_self_singerid",
    "seq_lis_list_aifm_singerid", "seq_cut_list_aifm_singerid", "u_comp_long_top_singer",
]

ATTN_TIMEGAPS = [
    "seq_lis_timegap", "seq_fav_timegap", "seq_self_timegap", "seq_cut_timegap", "seq_dust_timegap",
    "seq_lis_list_aifm_timegap", "seq_cut_list_aifm_timegap", "u_comp_timegaps_long", 
]

##################################################################

MHTA_HEAD = 4
MHTA_DIM = 16

DFN_SEQS = ["seq_lis", "seq_fav", "seq_cut", "seq_dust", ]

BASE_DIM = 8
POOL_DIM = 16
SMALL_DIM = 4
UIN_DIM = 64
TRACK_DIM = 64
SINGER_DIM = 32
FIX_TARGET_MAX_LEN = 64

class AifmRankModel(tf.keras.Model):
    def __init__(self, name, ):
        super().__init__(name=name)
        self.layer_dict = {}
        self.nm_inputs = {}
        self.model_inputs = {}
        self.model_outputs = {}
        self.current_batch_size = None
        self.call_training = None

        # attention
        for seq in ATTN_SONGS:
            self.build_mhta(f"mhta_{seq}")
        for qseq in DFN_SEQS:
            for kseq in DFN_SEQS:
                self.build_mhta(f"dfn_{qseq}_{kseq}")

        # senet
        self.senet_feats = (
            user_sparse_feats +
            item_sparse_feats +
            cross_sparse_feats +
            cartesian_sparse_feats +
            pool_tracks +
            pool_singers +
            pool_others +
            query_feats +
            ["uin", "songid"]
        )

        self.layer_dict[f"senet"] = MyMLP(
            hidden_units=[128, len(self.senet_feats)],
            activation="relu",
            output_activation="sigmoid",
            name=f"senet",
        )

        # dcn
        self.layer_dict["dcn"] = K.Sequential([
            MyCrossNet(layer=2, param="matrix", ),
            Dense(64, )
        ], name="dcn", )

        # sharebottom
        self.layer_dict[f"sharebottom"] = PPNetHiddenMLP(
            hidden_units=[1024, 1024, 1024, 64],
            activation="relu",
            reduce_ratio=1,
            name=f"sharebottom",
        )

        # task tower
        for task in TASKS:
            self.layer_dict[f"{task}_tower"] = MyMLP(
                hidden_units=[64, 1],
                activation="relu",
                name=f"{task}_tower",
            )

        # cpu targets aux vars
        self.cputar = self.add_weight(
            name="cputar", shape=(1, 1), trainable=False, initializer=tf.initializers.ones,)


        hstu_config = HSTUConfig(item_embedding_dim=TRACK_DIM+BASE_DIM,
                                 attn_dim=TRACK_DIM,  # 64
                                 num_blocks=2,
                                 num_heads=4,
                                 max_seq_len=ITEM_SEQ_LEN+FIX_TARGET_MAX_LEN,
                                 enable_fused_attention=True,
                                 enable_bias=False,
                                 meta_attention_type=MetaAttentionType.MultiTargetPureAttention,
                                 num_buckets=0)
        self.hstu_model = HSTU(hstu_config)

        mask_input_dim = 128
        # hstu_adapter
        self.hstu_adapter = tf.keras.Sequential([
            tf.keras.layers.Dense(mask_input_dim, activation='relu',
                                  kernel_initializer=tf.keras.initializers.RandomNormal(stddev=1e-5),
                                  name='hstu_proj1'),
            tf.keras.layers.Dense(mask_input_dim,
                                  kernel_initializer='zeros', bias_initializer='zeros', name='hstu_proj2')
        ])

        for layer in self.layers:
            layer.trainable = False

        self.beta = tf.Variable(0.1, trainable=False, dtype=tf.float32, name='kl_beta')
        # 新添加的MLP层（初始化为0）
        # build mlp layers
        self.new_hiddens = [128,64]
        for task_name in TASKS:
            self._build_mlp_layers(name=f"new_user_{task_name}", hiddens=self.new_hiddens, activation=tf.nn.relu, out_dim=1, zeros_init = True)




    def get_cp_emb(self, feature_name):
        if IS_CP:
            # 压缩模式，读取item/cross并铺平成2维
            emb_list = [self.nm_inputs[f"{feature_name}_{i}"] for i in range(COMPRESS_NUM)]  # cx[b,1,d]
            emb_concat = tf.concat(emb_list, axis=1, name=f"concat_{feature_name}")  # [b,c,d]
            emb_flat = flatten2d(emb_concat, name=f"flat_{feature_name}")  # [b*c,d]
            return emb_flat  # [b*c,d]
        else:
            # 正常模式，直接读
            emb = self.nm_inputs[feature_name]  # [b,d] or [b,1,d]
            if len(emb.get_shape().as_list()) == 3:
                emb = tf.reduce_sum(emb, axis=1)  # [b,1,d]->[b,d]
            return emb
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
    
    def build_mhta(self, name, head_dim=MHTA_DIM, num_head=MHTA_HEAD):
        self.layer_dict[f"wq_{name}"] = Dense(head_dim * num_head, use_bias=False, name=f"wq_{name}")
        self.layer_dict[f"wkv_{name}"] = Dense(head_dim * num_head * 2, use_bias=False, name=f"wkv_{name}")
        self.layer_dict[f"wo_{name}"] = Dense(head_dim * num_head, use_bias=False, name=f"wo_{name}")

    def mhta(self, name, inputs, tile_kvm=False, num_head=MHTA_HEAD, dim_head=MHTA_DIM):
        query, keys, mask = inputs
        l = keys.get_shape().as_list()[1]
        hq = self.layer_dict[f"wq_{name}"](query)  # [b,d]/[b*c,d]
        hkv = self.layer_dict[f"wkv_{name}"](keys)  # [b,l,2d]  calculate before tile
        hk, hv = tf.split(hkv, 2, axis=-1, )  # 2x[b,l,d]
        hqs = tf.reshape(hq, (-1, num_head, 1, dim_head))  # [b,h,1,d]
        hks = tf.transpose(tf.reshape(hk, (-1, l, num_head, dim_head)), perm=[0, 2, 3, 1])  # [b,h,d,l]
        hvs = tf.transpose(tf.reshape(hv, (-1, l, num_head, dim_head)), perm=[0, 2, 1, 3])  # [b,h,l,d]
        if tile_kvm:
            hks = tile_nd(hks, COMPRESS_NUM)  # [b*c,h,d,l]
            hvs = tile_nd(hvs, COMPRESS_NUM)  # [b*c,h,l,d]
            mask = tile_nd(mask, COMPRESS_NUM)  # [b*c,h,1,l]
        attn = tf.matmul(hqs, hks) / (dim_head ** 0.5)  # [b,h,1,l]
        attn_ws = tf.nn.softmax(attn + mask, axis=-1)  # [b,h,1,l]
        out = tf.matmul(attn_ws, hvs)  # [b,h,1,d]
        out = tf.reshape(out, (-1, num_head * dim_head))  # [b,h*d]
        out = self.layer_dict[f"wo_{name}"](out)
        return out

    def build_sparse_inputs(self):
        # attn query #########################################################################################

        uin_query = tile_nd(self.nm_inputs["query_uin"])
        track_query = self.get_cp_emb("query_songid")
        singer_query = self.get_cp_emb("query_singerid")
        attn_queries = [uin_query, track_query, singer_query, ]
        concat_query = tf.concat(attn_queries, axis=-1, name="concat_query")
        self.model_inputs["track_query"] = track_query
        self.model_inputs["singer_query"] = singer_query
        self.model_inputs["concat_query"] = concat_query
        self.current_batch_size = tf.shape(track_query)[0]

        # sparse emb #########################################################################################

        user_sparse_embs = []
        for fea in user_sparse_feats:
            emb = self.nm_inputs[fea]
            emb = tile_nd(emb)
            user_sparse_embs.append(emb)
        self.model_inputs["user_sparse_embs"] = user_sparse_embs

        item_sparse_embs = []
        for fea in item_sparse_feats:
            emb = self.get_cp_emb(fea)
            item_sparse_embs.append(emb)
        self.model_inputs["item_sparse_embs"] = item_sparse_embs

        new_cross4_embs = []
        for fea in cross_sparse_feats:
            emb = self.get_cp_emb(fea)
            new_cross4_embs.append(emb)
        self.model_inputs["new_cross4_embs"] = new_cross4_embs

        new_cart_embs = []
        for fea in cartesian_sparse_feats:
            emb = self.get_cp_emb(fea)
            new_cart_embs.append(emb)
        self.model_inputs["new_cart_embs"] = new_cart_embs

        # id emb #########################################################################################

        deep_embs = [
            tile_nd(self.nm_inputs["deep_uin"]),
            self.get_cp_emb("deep_songid"),
        ]
        self.model_inputs["deep_embs"] = deep_embs

        ppnet_embs = [
            tile_nd(self.nm_inputs["ppnet_uin"]),
            self.get_cp_emb("ppnet_songid"),
        ]
        self.model_inputs["ppnet_embs"] = ppnet_embs

        # seq pooling emb #########################################################################################

        pool_track_embs = []
        for seq in pool_tracks:
            if seq in DELETE_SEQS:
                emb = tf.zeros((self.current_batch_size, TRACK_DIM))
            else:
                if is_item_fea(seq):  # emb=cx[b,l,d]
                    seq_list = [self.nm_inputs[f"{seq}_{i}"] for i in range(COMPRESS_NUM)]  # cx[b,l,d]
                    seq_stack = tf.stack(seq_list, axis=1)  # cx[b,l,d]->[b,c,l,d]
                    seq_mean = tf.reduce_mean(seq_stack, axis=2)  # [b,c,l,d]->[b,c,d]
                    emb = flatten2d(seq_mean)  # [b*c,d]
                else:
                    emb = self.nm_inputs[seq]  # [b,l,d]
                    emb = tf.reduce_mean(emb, axis=1)  # [b,d]
                    emb = tile_nd(emb)  # [b*c,d]
            pool_track_embs.append(emb)
        self.model_inputs["pool_track_embs"] = pool_track_embs

        pool_singer_embs = []
        for seq in pool_singers:
            if seq in DELETE_SEQS:
                emb = tf.zeros((self.current_batch_size, SINGER_DIM))
            else:
                emb = self.nm_inputs[seq]  # [b,l,d]
                emb = tf.reduce_mean(emb, axis=1)  # [b,d]
                emb = tile_nd(emb)  # [b*c,d]
            pool_singer_embs.append(emb)
        self.model_inputs["pool_singer_embs"] = pool_singer_embs

        pool_other_embs = []
        for seq in pool_others:
            if seq in DELETE_SEQS:
                emb = tf.zeros((self.current_batch_size, 8))
            else:
                if is_item_fea(seq):  # emb=cx[b,l,d]
                    seq_list = [self.nm_inputs[f"{seq}_{i}"] for i in range(COMPRESS_NUM)]  # cx[b,l,d]
                    seq_stack = tf.stack(seq_list, axis=1)  # cx[b,l,d]->[b,c,l,d]
                    seq_mean = tf.reduce_mean(seq_stack, axis=2)  # [b,c,l,d]->[b,c,d]
                    emb = flatten2d(seq_mean)  # [b*c,d]
                else:
                    emb = self.nm_inputs[seq]  # [b,l,d]
                    emb = tf.reduce_mean(emb, axis=1)  # [b,d]
                    emb = tile_nd(emb)  # [b*c,d]
            pool_other_embs.append(emb)
        self.model_inputs["pool_other_embs"] = pool_other_embs

        # aggregate #########################################################################################

        # senet
        sparse_input_list = (
                user_sparse_embs +
                item_sparse_embs +
                new_cross4_embs +
                new_cart_embs +
                deep_embs +
                pool_track_embs +
                pool_singer_embs +
                pool_other_embs +
                [tf.stop_gradient(x) for x in attn_queries]
        )  # fx[b*c,d]
        print("sparse_input_list len:", len(sparse_input_list))
        for idx, (fea, emb) in enumerate(zip(self.senet_feats, sparse_input_list)):
            print(f"senet idx:{idx}, fea:{fea}, emb:{emb}")

        senet_input_emb = tf.concat([
            tf.stop_gradient(tf.concat(sparse_input_list, axis=-1)),
            tile_nd(self.nm_inputs["domain"]),  # [b,d]->[b*c,d]
        ], axis=-1)
        senet_output = self.layer_dict["senet"](senet_input_emb)  # [b*c,f]
        sparse_emb = AggregateEmbs(sparse_input_list, senet_output, name="sparse_emb") * self.cputar  # [b*c,d] [CPU]

        # ppnet #########################################################################################
        ppnet_input = tf.concat(ppnet_embs, axis=-1, name="ppnet_input", ) * self.cputar  # [CPU]

        # sample mask #########################################################################################
        sample_mask_bool = tf.reduce_any(tf.not_equal(track_query, 0.0), axis=-1, keepdims=True, )  # [b*c,1]
        self.model_outputs["sample_mask_bool"] = sample_mask_bool

        return sparse_emb, ppnet_input

    def build_target_attention(self):
        mhta_outputs = []
        mhta_output_dict = {}
        concat_query = self.model_inputs["concat_query"]  # [b*c,d]
        for seqs in [
            ["seq_lis", "seq_lis_singerid", "seq_lis_timegap", ],
            ["seq_fav", "seq_fav_singerid", "seq_fav_timegap", ],
            ["seq_self", "seq_self_singerid", "seq_self_timegap", ],
            ["seq_cut", "seq_cut_singerid", "seq_cut_timegap", ],
            ["seq_dust", "seq_dust_singerid", "seq_dust_timegap", ],
            ["seq_lis_list_aifm", "seq_lis_list_aifm_singerid", "seq_lis_list_aifm_timegap", ],
            ["seq_cut_list_aifm", "seq_cut_list_aifm_singerid", "seq_cut_list_aifm_timegap", ],
            ["u_comp_long_top", "u_comp_long_top_singer", "u_comp_long_top_cnt", ],
            ["playlongseq", "u_i_comp_songs_timegap", ],
            ["favlongseq", "u_i_favo_songs_timegap", ],
            ["selflongseq", "u_i_self_songs_timegap", ],
            ["user_profile_song_id", ],
        ]:
            song_seq = seqs[0]
            network_name = f"mhta_{song_seq}"

            if song_seq in ["seq_lis", "seq_fav", "seq_self", "seq_cut", "seq_dust",
                            "seq_lis_list_aifm", "seq_cut_list_aifm", ]:
                song_seq, singer_seq, timegap_seq = seqs
                tracks = self.nm_inputs[f"attn_{song_seq}"]
                singers = self.nm_inputs[f"attn_{singer_seq}"]
                timegaps = self.nm_inputs[f"attn_{timegap_seq}"]
                keys = tf.concat([tracks, singers, timegaps, ], axis=-1)  # [b,l,d]

            elif song_seq in ["user_profile_song_id", ]:
                keys = self.nm_inputs[f"attn_{song_seq}"]

            elif song_seq in ["u_comp_long_top", ]:
                song_seq, singer_seq, cnt_seq = seqs
                tracks = self.nm_inputs[f"attn_{song_seq}"]
                singers = self.nm_inputs[f"attn_{singer_seq}"]
                cnts = self.nm_inputs[f"attn_{cnt_seq}"]
                keys = tf.concat([tracks, singers, cnts, ], axis=-1)  # [b,l,d]

            elif song_seq in ["playlongseq", "favlongseq", "selflongseq", ]:
                if IS_CP:
                    seq_list = [self.nm_inputs[f"attn_{song_seq}_{i}"] for i in range(COMPRESS_NUM)]  # cx[b,l,d]
                    seq_stack = tf.stack(seq_list, axis=1)  # cx[b,l,d]->[b,c,l,d]
                    _, _, l, d = seq_stack.get_shape().as_list()
                    tracks = tf.reshape(seq_stack, [-1, l, d])  # [b*c,l,d]
                else:
                    tracks = self.nm_inputs[f"attn_{song_seq}"]

                l = tracks.get_shape().as_list()[1]
                timegaps = tf.stop_gradient(tf.zeros((self.current_batch_size, l, BASE_DIM)))
                keys = tf.concat([tracks, timegaps, ], axis=-1, name=f"{song_seq}_keys")

            else:
                raise NotImplementedError(song_seq)

            mask = BuildAddMask2d(keys, MHTA_HEAD)  # [b,h,1,l]
            input_list = [concat_query, keys, mask, ]
            tile_kvm = song_seq not in ["playlongseq", "favlongseq", "selflongseq", ]
            mhta_output = self.mhta(network_name, input_list, tile_kvm=tile_kvm)
            mhta_outputs.append(mhta_output)
            mhta_output_dict[song_seq] = [mhta_output, keys, mask, ]

        # dfn
        dfn_outputs = []
        for qseq in DFN_SEQS:
            dfn_query, _, _ = mhta_output_dict[qseq]
            for kseq in DFN_SEQS:
                network_name = f"dfn_{qseq}_{kseq}"
                _, dfn_keys, dfn_mask = mhta_output_dict[kseq]
                input_list = [dfn_query, dfn_keys, dfn_mask, ]
                dfn_output = self.mhta(network_name, input_list, tile_kvm=True)
                dfn_outputs.append(dfn_output)

        return mhta_outputs, dfn_outputs
    def get_cp_emb_cross(self, inputs, feature_name):
        if IS_CP:
            # 压缩模式，读取item/cross并铺平成2维
            emb_list = [inputs[f"{feature_name}_{i}"] for i in range(COMPRESS_NUM)]  # cx[b,1,d]
            emb_concat = tf.concat(emb_list, axis=1, name=f"concat_{feature_name}")  # [b,c,d]
            return emb_concat  # [b*c,d]
        else:
            # 正常模式，直接读
            emb = inputs[feature_name]  # [b,d] or [b,1,d]
            if len(emb.get_shape().as_list()) == 2:
                emb = tf.expand_dims(emb, axis=1)
            return emb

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
         
        hstu_token_seq = inputs["attn_u_comp_songs_long"]
        # target item特征放入token_features_dict
        target_items = self.get_cp_emb_cross(inputs, "query_songid") 
        hstu_timegap_seq = inputs["attn_u_comp_timegaps_long"]
        input_cats = tf.concat([hstu_token_seq, hstu_timegap_seq], axis = -1)  
        seq_sum_tensor = tf.reduce_sum(tf.abs(input_cats), axis=2)
        user_seq_lengths = last_non_zero_position(seq_sum_tensor)  # [batch, 1]
        # input_cats_reverse = reverse_non_padding(input_cats, user_seq_lengths)
        target_pad_len = FIX_TARGET_MAX_LEN - TARGET_MAX_LEN if FIX_TARGET_MAX_LEN - TARGET_MAX_LEN  > 0 else 0
        target_items = tf.concat([target_items, 
                    tf.zeros((tf.shape(target_items)[0], tf.shape(target_items)[1], BASE_DIM), dtype=target_items.dtype)
                ], axis=-1) 
        if target_pad_len > 0:
            target_items = tf.concat([target_items, 
                    tf.zeros((tf.shape(target_items)[0], target_pad_len, tf.shape(target_items)[2]), dtype=target_items.dtype)
                ], axis=1) 
        # hstu_seq = input_cats_reverse

        real_length = tf.reshape(user_seq_lengths, [-1])
        target_length = tf.ones_like(real_length) * FIX_TARGET_MAX_LEN
        reverse_x = tf.concat([target_items, input_cats], axis=1)
        x = tf.reverse_sequence(
            reverse_x, real_length + FIX_TARGET_MAX_LEN, seq_axis=1, batch_axis=0)

        hstu_input_lengths = tf.reshape(user_seq_lengths+FIX_TARGET_MAX_LEN, [-1])
        seq_offsets = tf.concat([tf.zeros(
            (1,), dtype=tf.int64), tf.cumsum(hstu_input_lengths, axis=0)],
            axis=0,
            name="lengths_to_seq_offsets")
        ragged_hstu_in = dense_to_ragged(x, seq_offsets, ITEM_SEQ_LEN+FIX_TARGET_MAX_LEN)
        ragged_hstu_out = self.hstu_model(inputs=self.build_hstu_input(ragged_hstu_in, seq_offsets, target_length),
                                          training=training)["output_embedding"]

    
        indices = seq_offsets[1:][:, tf.newaxis] - tf.range(1, 1+TARGET_MAX_LEN, dtype=seq_offsets.dtype) 

        # 展平索引以便一次性 gather
        flat_indices = tf.reshape(indices, [-1]) 


        # tf.print('[DEBUG] tfp ragged_hstu_out shape:', ragged_hstu_out.shape)
        hstu_target_step = tf.gather(ragged_hstu_out, flat_indices)
        # tf.print('[DEBUG] tfp hstu_target_step shape:', hstu_target_step.shape)
        hstu_target_step = tf.reshape(hstu_target_step, [-1, TRACK_DIM+BASE_DIM])  # [B, d]
        return hstu_target_step
    def call(self, inputs, training=None, mask=None):
        self.nm_inputs = inputs
        self.call_training = training
        self.model_outputs["beta"] = self.beta
        # preprocess labels
        for fea in dense_features + LABELS:
            label_name = f"label_{fea}"  # 输入[nm_inputs] 输出[model_outputs] 不能同名，否则上线会报错
            if is_item_fea(fea):
                self.model_outputs[label_name] = tf.reshape(tf.concat([
                    self.nm_inputs[f"{fea}_{i}"] for i in range(COMPRESS_NUM)
                ], axis=1), [-1, 1])  # cx[b,1]->[b,c]->[b*c,1]
            else:
                self.model_outputs[label_name] = self.nm_inputs[fea]

        # bottom
        sparse_emb, ppnet_input = self.build_sparse_inputs()
        mhta_outputs, dfn_outputs = self.build_target_attention()
        concat_emb = tf.concat([sparse_emb, ] + mhta_outputs + dfn_outputs, axis=-1, name="concat_emb")
        print("concat_emb:", concat_emb)  # 3184
        print("ppnet_input:", ppnet_input)  # 128

        # dcn
        dcn_output = self.layer_dict["dcn"](concat_emb)
        sb_input = tf.concat([concat_emb, dcn_output], axis=-1)
        sb_output = self.layer_dict["sharebottom"]([sb_input, ppnet_input], training)
        hstu_target_step = self.hstu_fn(inputs, training)
        hstu_output = self.hstu_adapter(hstu_target_step) 
        other_output = tf.concat([sb_output, dcn_output], axis=-1) 
        # tasks
        # tf.print('[DEBUG] tfp seq_emb shape:', other_output.shape, hstu_output.shape)
        tower_input = other_output +  hstu_output


        tower_input = tf.stop_gradient(tower_input)
        for idx, task in enumerate(TASKS):
            ref_logits = tf.stop_gradient(self.layer_dict[f"{task}_tower"](tower_input))
            self.model_outputs[f"ref_logit_{task}"] = ref_logits
            self.model_outputs[f"ref_pred_{task}"] = tf.sigmoid(ref_logits)

            logits = self._mlp_forward(f"new_user_{task}", f"new_user_{task}", tower_input, 
                                            self.new_hiddens, training, use_renet=True) +  ref_logits
            self.model_outputs[f"logit_{task}"] = logits    
            self.model_outputs[f"pred_{task}"] = tf.sigmoid(logits)

            for tidx in range(TARGET_MAX_LEN):
                retp = tf.reshape(tf.sigmoid(logits), (-1, TARGET_MAX_LEN, 1))[:,tidx,:]
                self.model_outputs[f"pred_{task}_{tidx}"] = retp
            

        return self.model_outputs


class AifmRankRunner(NumerousModel):
    def __init__(self, name):
        super().__init__(name)
        self.optimizer = tf.keras.optimizers.legacy.Adam(learning_rate=dense_lr)
        self.dnn_model = AifmRankModel("AifmRankModel")
        for task in TASKS:
            if task in DELETE_TASKS: continue
            self.add_metric(f"cross_auc_{task}", numerous.metrics.AUC(name=f"cross_auc_{task}"))
            self.add_metric(f"cross_gauc_{task}", numerous.metrics.AUC(name=f"cross_gauc_{task}"))
            self.add_metric(f"ref_cross_auc_{task}", numerous.metrics.AUC(name=f"ref_cross_auc_{task}"))
            self.add_metric(f"ref_cross_gauc_{task}", numerous.metrics.AUC(name=f"ref_cross_gauc_{task}"))
            self.add_metric(f"cross_{task}_bce_loss", numerous.metrics.Mean(name=f"cross_{task}_bce_loss"))

    def build_inputs(self):

        EMB_INITIALIZER = numerous.initializers.RandomUniform(minval=-0.001, maxval=0.001)
        EMB_OPTIMIZER = numerous.optimizers.Adam(learning_rate=sparse_lr)

        model_inputs = Inputs(
            optimizer=EMB_OPTIMIZER,
            initializer=EMB_INITIALIZER,
        )

        FEATURE_CONFIGS = []

        ############################################################################################################
        # old sparse emb

        FEATURE_CONFIGS += [
            # deep ids
            FeaSpec(sn="uin", dim=UIN_DIM, fn="deep_uin", tn=f"table_23"),
            FeaSpec(sn="songid", dim=TRACK_DIM, fn="deep_songid", tn=f"table_24", is_cp=IS_CP),

            # ppnet ids
            FeaSpec(sn="uin", dim=UIN_DIM, fn="ppnet_uin", tn=f"ppnet_deep_fm8_1024"),
            FeaSpec(sn="songid", dim=TRACK_DIM, fn="ppnet_songid", tn=f"ppnet_deep_fm8_1552", is_cp=IS_CP),

            # query ids
            FeaSpec(sn="uin", dim=UIN_DIM, fn="query_uin", tn=f"query_1024"),
            FeaSpec(sn="songid", dim=UIN_DIM, fn="query_songid", tn=f"query_1552", is_cp=IS_CP),
            FeaSpec(sn="singerid", dim=UIN_DIM, fn="query_singerid", tn=f"query_1554", is_cp=IS_CP),

            # domain id
            FeaSpec(sn="domain", dim=16),

            # cartesian features
            FeaSpec(sn="uin_singerid", dim=8, is_cp=IS_CP, hash_range=1e8),
            FeaSpec(sn="uin_singer_type", dim=8, is_cp=IS_CP, hash_range=1e8),
            FeaSpec(sn="uin_language_genre", dim=8, is_cp=IS_CP, hash_range=1e8),
            FeaSpec(sn="uin_i_iscover", dim=8, is_cp=IS_CP, hash_range=1e8),

            FeaSpec(sn="sex_singerid", dim=8, is_cp=IS_CP, hash_range=1e7),
            FeaSpec(sn="age_singerid", dim=8, is_cp=IS_CP, hash_range=1e7),
            FeaSpec(sn="city_singerid", dim=8, is_cp=IS_CP, hash_range=1e7),
            FeaSpec(sn="hour_singerid", dim=8, is_cp=IS_CP, hash_range=1e7),
            FeaSpec(sn="ostype_singerid", dim=8, is_cp=IS_CP, hash_range=1e7),

            FeaSpec(sn="sex_songid", dim=16, is_cp=IS_CP, hash_range=1e7),
            FeaSpec(sn="age_songid", dim=16, is_cp=IS_CP, hash_range=1e7),
            FeaSpec(sn="city_songid", dim=16, is_cp=IS_CP, hash_range=1e7),
            FeaSpec(sn="hour_songid", dim=16, is_cp=IS_CP, hash_range=1e7),
            FeaSpec(sn="ostype_songid", dim=16, is_cp=IS_CP, hash_range=1e7),

        ]


        ############################################################################################################
        # new sparse emb

        for fea in user_sparse_feats:
            slot = FEA2SLOT[fea]
            spce = FeaSpec(sn=fea, dim=BASE_DIM, tn=f"fm8_{slot}")
            FEATURE_CONFIGS.append(spce)

        for fea in item_sparse_feats:
            slot = FEA2SLOT[fea]
            spec = FeaSpec(sn=fea, dim=BASE_DIM, tn=f"fm8_{slot}", is_cp=IS_CP)
            FEATURE_CONFIGS.append(spec)

        for fea in cross_sparse_feats:
            slot = FEA2SLOT[fea]
            spec = FeaSpec(sn=fea, dim=SMALL_DIM, tn=f"cross4_{slot}", is_cp=IS_CP)
            FEATURE_CONFIGS.append(spec)

        ############################################################################################################
        # new sequence pooling emb

        for seq in pool_tracks + pool_singers + pool_others:
            if seq in DELETE_SEQS: continue
            dim = POOL_DIM if seq in pool_tracks else BASE_DIM
            # slot = FEA2SLOT[seq]
            if is_item_fea(seq):  # SIM序列
                feature_names, slot_ids, lengths = [], [], []
                for i in range(COMPRESS_NUM):
                    feature_names.append(f"{seq}_{i}")
                    slot_ids.append(FEA2SLOT[seq] + i * COMPRESS_OFFSET)
                    lengths.append(SEQLEN[seq])
                model_inputs.add_share_embedding_features(
                    feature_names=feature_names,
                    slot_ids=slot_ids,
                    embedding_dim=dim,
                    table_name=seq,
                    lengths=lengths,
                    merge_out=False,
                    combiner=concat_combiner(lengths),
                    optimizer=EMB_OPTIMIZER,
                    initializer=EMB_INITIALIZER,
                    dump_dtype=numerous.int8,
                )
            else:  # 普通user序列
                spec = FeaSpec(sn=seq, dim=dim, combiner=concat_combiner(SEQLEN[seq]), tn=seq)
                FEATURE_CONFIGS.append(spec)

        ############################################################################################################
        # shared sparse emb

        FEATURE_CONFIGS += [
            FeaSpec(
                sn="u_comp_long_top_cnt",
                fn="attn_" + "u_comp_long_top_cnt",
                tn="count_seq",
                dim=BASE_DIM,
                combiner=concat_combiner(SEQLEN["u_comp_long_top_cnt"]),
            )
        ]

        def add_attn_song_emb(modelzoo_inputs, table_name):
            feature_names, slot_ids, lengths = [], [], []

            # sequence id
            for seq in ATTN_SONGS:
                if is_item_fea(seq):
                    for i in range(COMPRESS_NUM):
                        feature_names.append(f"attn_{seq}_{i}")
                        slot_ids.append(FEA2SLOT[seq] + i * COMPRESS_OFFSET)
                        lengths.append(SEQLEN[seq])
                else:
                    feature_names.append(f"attn_{seq}")
                    slot_ids.append(FEA2SLOT[seq])
                    lengths.append(SEQLEN[seq])

            modelzoo_inputs.add_share_embedding_features(
                feature_names=feature_names,
                slot_ids=slot_ids,
                embedding_dim=TRACK_DIM,
                table_name=table_name,
                lengths=lengths,
                merge_out=False,
                combiner=concat_combiner(lengths),
                optimizer=EMB_OPTIMIZER,
                initializer=EMB_INITIALIZER,
                dump_dtype=numerous.int8,
            )

        def add_attn_singer_emb(modelzoo_inputs, table_name):
            feature_names, slot_ids, lengths = [], [], []

            # sequence id
            for seq in ATTN_SINGERS:
                if is_item_fea(seq):
                    for i in range(COMPRESS_NUM):
                        feature_names.append(f"attn_{seq}_{i}")
                        slot_ids.append(FEA2SLOT[seq] + i * COMPRESS_OFFSET)
                        lengths.append(SEQLEN[seq])
                else:
                    feature_names.append(f"attn_{seq}")
                    slot_ids.append(FEA2SLOT[seq])
                    lengths.append(SEQLEN[seq])

            modelzoo_inputs.add_share_embedding_features(
                feature_names=feature_names,
                slot_ids=slot_ids,
                embedding_dim=SINGER_DIM,
                table_name=table_name,
                lengths=lengths,
                merge_out=False,
                combiner=concat_combiner(lengths),
                optimizer=EMB_OPTIMIZER,
                initializer=EMB_INITIALIZER,
                dump_dtype=numerous.int8,
            )

        def add_attn_timegap_emb(modelzoo_inputs, table_name):
            feature_names, slot_ids, lengths = [], [], []

            # sequence id
            for seq in ATTN_TIMEGAPS:
                if is_item_fea(seq):
                    for i in range(COMPRESS_NUM):
                        feature_names.append(f"attn_{seq}_{i}")
                        slot_ids.append(FEA2SLOT[seq] + i * COMPRESS_OFFSET)
                        lengths.append(SEQLEN[seq])
                else:
                    feature_names.append(f"attn_{seq}")
                    slot_ids.append(FEA2SLOT[seq])
                    lengths.append(SEQLEN[seq])

            modelzoo_inputs.add_share_embedding_features(
                feature_names=feature_names,
                slot_ids=slot_ids,
                embedding_dim=BASE_DIM,
                table_name=table_name,
                lengths=lengths,
                merge_out=False,
                combiner=concat_combiner(lengths),
                optimizer=EMB_OPTIMIZER,
                initializer=EMB_INITIALIZER,
                dump_dtype=numerous.int8,
            )

        add_attn_song_emb(model_inputs, "table_41")
        add_attn_timegap_emb(model_inputs, "table_42")
        add_attn_singer_emb(model_inputs, "table_43")

        ####################################
        # dense & labels

        for fea in dense_features + LABELS:
            slot_id = FEA2SLOT[fea]
            upper_bound = SEQLEN[fea] if fea in SEQLEN else 1
            # feature_name = fea if fea in dense_features else f"label_{fea}"
            if is_item_fea(fea):
                for i in range(COMPRESS_NUM):
                    model_inputs.add_dense_feature(
                        feature_name=f"{fea}_{i}",
                        slot_id=(slot_id + i * COMPRESS_OFFSET),
                        lower_bound=1,
                        upper_bound=upper_bound,
                    )
            else:
                model_inputs.add_dense_feature(
                    feature_name=fea,
                    slot_id=slot_id,
                    lower_bound=1,
                    upper_bound=upper_bound,
                )

        ############################################################################################################
        # build inputs

        parse_feature_configs(model_inputs, FEATURE_CONFIGS, EMB_OPTIMIZER, EMB_INITIALIZER)
        return model_inputs

    def call(self, inputs, training=False):
        model_inputs = self.preprocess_inputs(inputs)
        for k, v in model_inputs.items():
            print(f"inputs k:{k},v:{v}")
        pred_tensors = self.dnn_model(model_inputs, training)
        return pred_tensors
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


                # playtime = pred_tensors["label_playtime"]
        # sum_playtime = pred_tensors["label_sum_playtime"]
        # duration = pred_tensors["label_duration"]

        # 获取模型输出 [batch_size, 5]
        scores = tf.reshape(model_outputs["pred_like"], [-1, TARGET_MAX_LEN]) 
        ref_scores = tf.reshape(model_outputs["ref_pred_like"], [-1, TARGET_MAX_LEN]) 
        # tf.print("model_outputs",model_outputs)
        # 计算每个歌曲的回报值 [batch_size, 5]





        like_label = tf.reshape(tf.where(labels["label_is_like"] +
                        labels["label_is_share"] +
                        labels["label_is_add_like"] +
                        labels["label_is_favor"] > 0, 1.0, 0.0), [-1, TARGET_MAX_LEN]) 

        playtime_r = labels["label_playtime"] /(labels["label_duration"] + 1e-3)
        play_label = tf.reshape(tf.where(labels["label_playtime"] > 15, playtime_r, -1/(tf.math.abs(labels["label_playtime"])+1.0)), [-1, TARGET_MAX_LEN])
        play_label = tf.clip_by_value(play_label, -1.0, 1.0)
        play_label = tf.where((like_label>0)&(play_label<0), tf.zeros_like(play_label), play_label)
        rewards = play_label + like_label

        mask = tf.reshape(tf.cast(labels["sample_mask_bool"], tf.float32), [-1, TARGET_MAX_LEN])  

        # tf.print("mask", mask, "aifm_playtime:", labels["aifm_playtime"],
        #          "playtime_r:", playtime_r,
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
        for task_name in TASKS:
            task_pred_score = tf.reshape(model_outputs["pred_"+task_name], [-1, TARGET_MAX_LEN])
            task_ref_score = tf.reshape(model_outputs["ref_pred_"+task_name], [-1, TARGET_MAX_LEN])
            kl += self.calculate_k3_kl_divergence(task_pred_score, task_ref_score, mask>0.5)  # [batch_size, 5]
            tf.print(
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
                )

        valid_kl = tf.boolean_mask(kl, mask > 0.5)  
        beta = model_outputs["beta"]
        if tf.size(valid_kl) > 0:
            avg_kl = tf.reduce_mean(valid_kl)
            
            # 根据平均KL散度动态调整β
            # 如果平均KL散度大于目标值，增加β以加强惩罚
            # 如果平均KL散度小于目标值，减少β以减弱惩罚
            if avg_kl > TARGET_KL:
                # KL散度太大，需要加强惩罚
                new_beta = beta * BETA_ADJUST_FACTOR
            else:
                # KL散度太小，可以减弱惩罚
                new_beta = beta / BETA_ADJUST_FACTOR
            
            # 确保β在合理范围内
            new_beta = tf.clip_by_value(new_beta, MIN_BETA, MAX_BETA)
            
            # 更新β值
            beta.assign(new_beta)
        

        masked_kl_loss = tf.where(mask > 0.5, beta*kl, 0.0)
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
        # mask_flag = tf.reduce_any(mask > 0, axis=1)
        valid_mask = mask > 0.5

        # 检查每个batch是否有有效数据
        batch_has_valid = tf.reduce_any(valid_mask, axis=1, keepdims=True)  # [batch_size, 1]

        # 计算每个batch的有效奖励数量
        valid_count = tf.reduce_sum(tf.cast(valid_mask, tf.float32), axis=1, keepdims=True)  # [batch_size, 1]
        
        # 计算每个batch的有效奖励总和
        reward_sum = tf.reduce_sum(tf.where(valid_mask, rewards, 0.0), axis=1, keepdims=True)  # [batch_size, 1]
        
        # 计算每个batch的有效奖励均值
        mean_reward = tf.where(
            batch_has_valid,
            reward_sum / tf.maximum(valid_count, 1.0),
            0.0
        )
        # 计算每个batch的有效奖励方差
        squared_diff = tf.where(
            valid_mask, 
            tf.square(rewards - mean_reward), 
            0.0
        )  # [batch_size, 5]
        
        variance = tf.where(
            batch_has_valid,
            tf.reduce_sum(squared_diff, axis=1, keepdims=True) / tf.maximum(valid_count, 1.0),
            0.0
        ) 
        
        # 计算标准差
        std_reward = tf.where(
            batch_has_valid,
            tf.sqrt(variance + 1e-8),
            1.0  # 避免除0
        )  # [batch_size, 1]
        
        # 计算归一化优势函数（用于valid_count>1的情况）
        normalized_advantages = (rewards - mean_reward)  / std_reward  # [batch_size, 5]
        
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
    def compute_loss(self, label_tensors, pred_tensors, weights=None, training=None):
        # # 导出模型，梯度截断
        # # 会报错：ValueError: No gradients provided for any variable:[...]
        # if sparse_lr == 0.0 and dense_lr == 0.0:
        #     for k, v in pred_tensors.items():
        #         pred_tensors[k] = tf.stop_gradient(v)
        #         print(f"lr=0, pred_tensors k={k},v={pred_tensors[k]}")

        hash_uin = tile_nd(pred_tensors["label_hash_uin"], COMPRESS_NUM)  # [b,1]->[b*c,1]
        sample_mask_bool = pred_tensors["sample_mask_bool"]  # [b*c,1]
        sample_mask_f = tf.cast(sample_mask_bool, tf.float32)  # [b*c,1]
        # playtime = pred_tensors["label_playtime"]
        # sum_playtime = pred_tensors["label_sum_playtime"]
        # duration = pred_tensors["label_duration"]

        like = tf.where(pred_tensors["label_is_like"] +
                        pred_tensors["label_is_share"] +
                        pred_tensors["label_is_add_like"] +
                        pred_tensors["label_is_favor"] > 0, 1.0, 0.0)

        # dislike = tf.where(pred_tensors["label_is_dislike"] +
        #                    pred_tensors["label_is_unfavor"] +
        #                    pred_tensors["label_is_del"] > 0, 1.0, 0.0)

        # # 完播/收藏混合任务,剔除拉黑, playtime->sum_playtime
        # play = tf.where(tf.logical_and(
        #     tf.logical_and(duration > 0.0, dislike == 0.0),  # 听完才拉黑，每天过滤掉大约2k条样本
        #     tf.logical_or(sum_playtime >= 0.75 * duration, like > 0, ),  # 75%完播 or 收藏
        # ), 1.0, 0.0)

        label_dict = {
            # "play": play,
            "like": like,
            # "dislike": dislike,
        }

        total_loss = 0
        loss_coef = 1.0
        if IS_GRPO:
            session_avg_policy_loss, session_avg_kl = self.batch_grpo_loss(pred_tensors, pred_tensors, training=training)
            total_loss += tf.reshape(session_avg_policy_loss + session_avg_kl, [-1,1])
            loss_coef = 0.0
        for task in TASKS:
            if task in DELETE_TASKS: continue
            preds = pred_tensors[f"pred_{task}"]  # [b*c,1]
            logits = pred_tensors[f"logit_{task}"]  # [b*c,1]
            ref_preds = pred_tensors[f"ref_pred_{task}"]  # [b*c,1]
            ref_logits = pred_tensors[f"ref_logit_{task}"]  # [b*c,1]
            labels = label_dict[task]  # [b*c,1]
            bce_loss = tf.nn.sigmoid_cross_entropy_with_logits(labels=labels, logits=logits)  # [b*c,1]

            # get real samples
            group_id = hash_uin
            if IS_CP:
                bce_loss *= sample_mask_f
                bce_loss = tf.boolean_mask(bce_loss, sample_mask_bool)
                preds = tf.boolean_mask(preds, sample_mask_bool)
                labels = tf.boolean_mask(labels, sample_mask_bool)
                group_id = tf.boolean_mask(hash_uin, sample_mask_bool)
                ref_preds = tf.boolean_mask(ref_preds, sample_mask_bool)

            # cross domain metrics
            total_loss += loss_coef*bce_loss
            self.get_metric(f"cross_{task}_bce_loss").update_state(bce_loss)
            # self.get_metric(f"cross_{task}_label").update_state(labels)
            # self.get_metric(f"cross_{task}_pred").update_state(preds)
            self.get_metric(f"cross_auc_{task}").update_state(labels, preds)
            self.get_metric(f"cross_gauc_{task}").update_state(labels, preds, group_id=group_id)
            
            self.get_metric(f"ref_cross_auc_{task}").update_state(labels, ref_preds)
            self.get_metric(f"ref_cross_gauc_{task}").update_state(labels, ref_preds, group_id=group_id)

        return total_loss

    def run(self, train_dataset_config=None, test_dataset_config=None):
        dataset = numerous.data.train_dataset_from_config()
        while dataset.next_partition():
            for batch_data in iter(dataset):
                self.train_step(batch_data)


numerous.cluster.start(numerous.cluster.get_cluster_config(run_mode=numerous.cluster.RunMode.CLUSTER))
with numerous.distribute.get_strategy().scope():
    model = AifmRankRunner("AifmRankRunner")
    model.init_by_run_config(numerous.train.RunConfig(GPU_CONFIG))
    model.run()
numerous.cluster.stop()


"""
cpu targets
StatefulPartitionedCall/AifmRankRunner/AifmRankModel/sparse_emb
StatefulPartitionedCall/AifmRankRunner/AifmRankModel/ppnet_input



"""


