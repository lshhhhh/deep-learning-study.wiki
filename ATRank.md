# ATRank: An Attention-Based User Behavior Modeling Framework for Recommendation
> 논문: https://arxiv.org/pdf/1711.06632.pdf  
> 코드: https://github.com/jinze1994/ATRank

* 이 논문은 "user - object 간의 binary 관계"와 관련하여 설명될 수 있는 **일반적인 user behaviors**에 초점을 맞추고 있다.
* User behavior는 다음과 같이 tuple로 나타낸다.
  * {a=action, o=object, t=timestamp}
  * Behavior type: `item`, `coupon`, `query`, ... (우리의 경우에는 `clk`, `conv`)
  * a<sub>j</sub>는 behavior type에 따라 존재하지 않을 수도 있다.

## Architecture
<img src="https://cdn-images-1.medium.com/max/2000/1*FRmav7gCL6Rv2HNhB93dHQ.png" width="800">


## Data
* Amazon
  * http://jmcauley.ucsd.edu/data/amazon/
  * 각 user당 behavior sequence (b<sub>1</sub>, b<sub>2</sub>, ..., b<sub>k</sub>, ..., b<sub>n</sub>)
    * Input: Sequence b<sub>1</sub> ~ b<sub>k</sub>
    * Label: b<sub>k+1</sub> (k+1을 예측하기)
  * Train: k = 1, 2, ..., n-2
  * Test: k = n-1
* `multi/input.py`
  ```
        # u: user id
        # i: [item || query || coupon] id (config['net_type']에 따라 결정)
        # y: target behavior
        # i_sl: item seq len (behavior 1)
        # q_sl: query seq len (behavior 2)
        # c_sl: coupon seq len (behavior 3)

        u, i, y, i_sl, q_sl, c_sl = [], [], [], [], [], []

        # Batch의 각 tuple은 특정 user에 대한 behavior sequence를 의미
        ## t = (user_id, 
        ##      item_id_list, item_act_list, item_timestamp_list, 
        ##      query_id_list, query_timestamp_list, 
        ##      coupon_id_list, coupon_timestamp_list,
        ##      item_??_list, target)

        for t in batch_data:
            u.append(t[0])

            assert(len(t[2]) == len(t[3]) and len(t[3]) == len(t[4]))
            i_sl.append(len(t[2]))

            assert(len(t[5]) == len(t[6]))
            q_sl.append(len(t[5]))

            assert(len(t[7]) == len(t[8]))
            c_sl.append(len(t[7]))

            i.append(t[9])
            y.append(t[10])


        # 각 behavior의 sequence를 max sequence length만큼 padding
        ## Behavior 1
        hist_i_id = np.zeros([len(batch_data), max(i_sl)], np.int64)
        hist_i_act = np.zeros([len(batch_data), max(i_sl)], np.int64)
        hist_i_time = np.zeros([len(batch_data), max(i_sl)], np.int64)
        k = 0
        for t in batch_data:
            for l in range(len(t[2])):
                hist_i_id[k][l] = t[2][l]
                hist_i_act[k][l] = t[3][l]
                hist_i_time[k][l] = t[4][l]
            k += 1

        ## Behavior 2
        hist_q_id = np.zeros([len(batch_data), max(q_sl)], np.int64)
        hist_q_time = np.zeros([len(batch_data), max(q_sl)], np.int64)
        k = 0
        for t in batch_data:
            for l in range(len(t[5])):
                hist_q_id[k][l] = t[5][l]
                hist_q_time[k][l] = t[6][l]
            k += 1

        ## Behavior 3
        ...

        return self.i, \
                (u, i, y, \
                hist_i_id, hist_i_act, hist_i_time, i_sl, \
                hist_q_id, hist_q_time, q_sl, \
                hist_c_id, hist_c_time, c_sl)
  ```

***
## Process

* User **U** = {(a<sub>j</sub>, o<sub>j</sub>, t<sub>j</sub>) | j = 1, 2, ..., m}

### Raw Feature Spaces
> 나누기
* **U**를 behavior type에 따라 partition (bg: behavior groups)
  * **G** = {bg<sub>1</sub>, bg<sub>2</sub>, ... , bg<sub>n</sub>}
  * **U** = U<sub>i=1</sub><sup>n</sup> bg<sub>i</sub>

### Behavior Embedding Spaces
> Embedding하기
* i: bg의 index
* j: bg<sub>i</sub>에 속한 tuple index (j번째 tuple)
* 같은 bg<sub>i</sub>에 속한 tuple (a<sub>j</sub>, o<sub>j</sub>, t<sub>j</sub>)들은 같은 embedding building block(f<sub>i</sub>)으로 embed
  * u<sub>ij</sub> = f<sub>i</sub>(a<sub>j</sub>, o<sub>j</sub>, t<sub>j</sub>)
* 함수 f<sub>i</sub>는 어떤 변환을 의미하는가?
  * o<sub>j</sub>의 raw features는 concat
  * a<sub>j</sub>, t<sub>j</sub>는 Temporal(시간) & Behavior Type(행동) Encoding
  * **Temporal & Behavior Type Encoding**
    * Temporal Encoding(t<sub>j</sub>)
      * RNN, CNN을 사용하지 않고도 sequence 시간 정보를 보존하기 위해서는 t<sub>j</sub>를 잘 encoding해야한다.
      * 연속적으로 이루어져있는 time feature를 바로 encoding하는 것은 어렵다.
        * -> **Bucketize** (continuous -> categorial)
          > ex) [0, 1), [1, 2), ..., [2<sup>k</sup>, 2<sup>k+1</sup>), .. -> 0, 1, ..., k, ...
      * 이후 encoding lookup (embedding)
    * Behavior Type Encoding(a<sub>j</sub>)
      * encoding lookup (embedding)
  * u<sub>ij</sub> = emb<sub>i</sub><sup>o</sup>(o<sub>j</sub>) + lookup<sub>i</sub><sup>t</sup>(bucketize<sub>i</sub>(t<sub>j</sub>)) + lookup<sub>i</sub><sup>a</sup>(a<sub>j</sub>)  
      = shape(`feature embedding dim`)  
    `multi/model.py`
    ```
        hist_i_emb = tf.concat([
            # o
            tf.nn.embedding_lookup(item_emb_w, self.hist_i_id),
            tf.nn.embedding_lookup(shop_emb_w, tf.gather(item_feat_shop_list, self.hist_i_id)),
            tf.nn.embedding_lookup(cate_emb_w, tf.gather(item_feat_cate_list, self.hist_i_id)),
            tf.nn.embedding_lookup(brand_emb_w, tf.gather(item_feat_brand_list, self.hist_i_id)),
            # a
            tf.nn.embedding_lookup(action_emb_w, self.hist_i_act),
            # t
            tf.one_hot(self.hist_i_time, 12, dtype=tf.float32),
            ], 2)

        hist_q_emb = tf.concat([
            # o
            tf.nn.embedding_lookup(query_emb_w, self.hist_q_id),
            # t
            tf.one_hot(self.hist_q_time, 12, dtype=tf.float32),
            ], 2)

        hist_c_emb = tf.concat([
            # o
            tf.nn.embedding_lookup(coupon_emb_w, self.hist_c_id),
            tf.nn.embedding_lookup(shop_emb_w, tf.gather(coupon_feat_shop_list, self.hist_c_id)),
            tf.nn.embedding_lookup(cate_emb_w, tf.gather(coupon_feat_cate_list, self.hist_c_id)),
            # t
            tf.one_hot(self.hist_c_time, 12, dtype=tf.float32),
            ], 2)
    ```

-> 이 layer의 최종 output: **B** = {u<sub>bg<sub>1</sub></sub>, u<sub>bg<sub>2</sub></sub>, ... , u<sub>bg<sub>n</sub></sub>}  
 (이때, u<sub>bg<sub>i</sub></sub> = concat<sub>j</sub>(u<sub>ij</sub>) = shape(`group i의 원소(behavior) 수`, `feature embedding dim`))
* Embedding Sharing
  * Shop id, category id와 같은 것은 items, coupons와 같은 behaviors의 objects에서 같은 의미를 가지므로 함께 sharing이 가능하다.  
    `multi/model.py`
    ```
        shop_emb_w = tf.get_variable('shop_emb_w', [self.config['shop_count'], 64])
        cate_emb_w = tf.get_variable("cate_emb_w", [self.config['cate_count'], 64])
    ```
  * 하지만 behavior group간의 temporal encoding lookup과 같은 경우에는 sharing하지 않는다. behavior마다 time이 의미하는 것이 다를 수 있기 때문.

### Latent Semantic Spaces
* **B**는 u<sub>bg<sub>i</sub></sub>가 i마다 길이가 다르므로, 모두 같은 길이 vector로 projection한다.  
  `multi/model.py`
  ```
  i_layer = Dense(self.config['hidden_units'], name='i_layer')
  q_layer = Dense(self.config['hidden_units'], name='q_layer')
  c_layer = Dense(self.config['hidden_units'], name='c_layer')

  hist_i_emb = i_layer(hist_i_emb)
  hist_q_emb = q_layer(hist_q_emb)
  hist_c_emb = c_layer(hist_c_emb)
  ```
* **S** = concat<sup>(0)</sup>(F<sub>M<sub>1</sub></sub>(u<sub>bg<sub>1</sub></sub>), F<sub>M<sub>2</sub></sub>(u<sub>bg<sub>2</sub></sub>), ..., F<sub>M<sub>n</sub></sub>(u<sub>bg<sub>n</sub></sub>)) (F<sub>M<sub>i</sub></sub>: group i의 projection 함수)  
  `multi/model.py`
  ```
  hist_emb = tf.concat([hist_i_emb, hist_q_emb, hist_c_emb], 1)
  ```
* **S<sub>k</sub>** = F<sub>P<sub>k</sub></sub>(**S**) (F<sub>P<sub>k</sub></sub>: k번째 semantic space를 만드는 projection 함수)
* 결론적으로, 
  * u<sub>bg<sub>i</sub></sub> = shape(`group i의 원소(behavior) 수`, `feature embedding dim`)
  * **S<sub>k</sub>** = shape(`모든 일어난 behavior 수`, `k번째 semantic space dim`)

### Self-Attention Layer

### Downstream Application Network
#### Vanilla attention
> final context vector 생성