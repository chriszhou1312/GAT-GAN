import tensorflow.compat.v1 as tf

# Set global random seeds
tf.set_random_seed(2024)

class GATGAN_Network():

    def __init__(self, hidden_dims, hidden_dims_dis, alpha=0.8, nonlinear=True, weight_decay=0.0001,
                 features_weight=200, gcn_weight=10, cluster_weight=50000, gloss_weight=1):
        self.n_layers = len(hidden_dims) - 1
        self.n_layers_dis = len(hidden_dims_dis) - 1
        self.alpha = alpha
        self.W, self.v, self.prune_v, self.dis_w, self.cluster_layer = self.define_weights(hidden_dims, hidden_dims_dis)
        self.C = {}
        self.prune_C = {}
        self.nonlinear = nonlinear
        self.weight_decay = weight_decay
        self.fake_in_list = []
        self.features_weight = features_weight
        self.gcn_weight = gcn_weight
        self.cluster_weight = cluster_weight
        self.gloss_weight = gloss_weight

    def __call__(self, A, prune_A, X, real_distribution):

        # Encoder
        H = X
        for layer in range(self.n_layers):
            H = self.__encoder(A, prune_A, H, layer)
            if self.nonlinear:
                if layer != self.n_layers - 1:
                    H = tf.nn.leaky_relu(H, alpha=0.2)  # Use leaky_relu activation function
        # Final node representations
        self.H = H

        # Decoder
        for layer in range(self.n_layers - 1, -1, -1):
            H = self.__decoder(H, layer)
            if self.nonlinear:
                if layer != 0:
                    H = tf.nn.leaky_relu(H, alpha=0.2)  # Use leaky_relu activation function
        X_ = H

        # The reconstruction loss of node features
        features_loss = tf.sqrt(tf.reduce_sum(tf.reduce_sum(tf.pow(X - X_, 2))))

        for layer in range(self.n_layers):
            weight_decay_loss = 0
            weight_decay_loss += tf.multiply(tf.nn.l2_loss(self.W[layer]), self.weight_decay, name='weight_loss')

        if self.alpha == 0:
            self.Att_l = self.C
        else:
            self.Att_l = {'C': self.C, 'prune_C': self.prune_C}

        fake_in = self.H
        real_in = real_distribution
        self.fake_z = self.latent_discriminator(fake_in, self.n_layers_dis)
        self.real_z = self.latent_discriminator(real_in, self.n_layers_dis)

        # WGAN loss
        self.d_loss = tf.reduce_mean(self.fake_z) - tf.reduce_mean(self.real_z)  # Real sample score should be greater than fake
        self.g_loss = -tf.reduce_mean(self.fake_z)  # Generator wants to increase fake sample score

        # Compute gradient penalty
        alpha = tf.random_uniform(shape=[tf.shape(real_in)[0], 1], minval=0., maxval=1.)
        interpolates = alpha * real_in + (1 - alpha) * fake_in  # Linear interpolation
        interpolates_out = self.latent_discriminator(interpolates, self.n_layers_dis)  # Discriminator output

        gradients = tf.gradients(interpolates_out, [interpolates])[0]  # Compute gradients
        grad_l2 = tf.sqrt(tf.reduce_sum(tf.square(gradients), axis=1))
        gradient_penalty = tf.reduce_mean((grad_l2 - 1.0) ** 2)  # (||grad|| - 1)^2
        self.d_loss += gradient_penalty  # Add gradient penalty, lambda=10.0

        # Compute final Loss
        self.loss = self.features_weight * features_loss + weight_decay_loss
        self.Loss = self.features_weight * features_loss + weight_decay_loss + self.gloss_weight * self.g_loss

        return self.g_loss, self.d_loss, self.Loss, self.loss, self.H, self.Att_l, X_

    def latent_discriminator(self, inputs, n_layers):
        cur_input = inputs
        for layer in range(n_layers+1):
            cur_input = self.__discriminator(cur_input, layer)
            if self.nonlinear:
                if layer != self.n_layers_dis:
                    cur_input = tf.nn.leaky_relu(cur_input, alpha=0.2)
        return cur_input

    def __discriminator(self, inputs, layer):
        inputs = tf.matmul(inputs, self.dis_w[layer])
        return inputs

    def __encoder(self, A, prune_A, H, layer):
        H = tf.matmul(H, self.W[layer])
        if layer == self.n_layers - 1:
            return H
        self.C[layer] = self.graph_attention_layer(A, H, self.v[layer], layer)
        if self.alpha == 0:
            return tf.sparse_tensor_dense_matmul(self.C[layer], H)
        else:
            self.prune_C[layer] = self.graph_attention_layer(prune_A, H, self.prune_v[layer], layer)
            return (1 - self.alpha) * tf.sparse_tensor_dense_matmul(self.C[layer],
                                                                    H) + self.alpha * tf.sparse_tensor_dense_matmul(
                self.prune_C[layer], H)

    def __decoder(self, H, layer):
        H = tf.matmul(H, self.W[layer], transpose_b=True)
        if layer == 0:
            return H
        if self.alpha == 0:
            return tf.sparse_tensor_dense_matmul(self.C[layer - 1], H)
        else:
            return (1 - self.alpha) * tf.sparse_tensor_dense_matmul(self.C[layer - 1],
                                                                    H) + self.alpha * tf.sparse_tensor_dense_matmul(
                self.prune_C[layer - 1], H)

    # Previous code, parameter initialization not changed
    def define_weights(self, hidden_dims, hidden_dims_dis):
        with tf.variable_scope('AE', reuse=tf.AUTO_REUSE):
            W = {}
            for i in range(self.n_layers):
                W[i] = tf.get_variable("W%s" % i, shape=(hidden_dims[i], hidden_dims[i + 1]))

            Ws_att = {}
            for i in range(self.n_layers - 1):
                v = {}
                v[0] = tf.get_variable("v%s_0" % i, shape=(hidden_dims[i + 1], 1))
                v[1] = tf.get_variable("v%s_1" % i, shape=(hidden_dims[i + 1], 1))

                Ws_att[i] = v

            prune_Ws_att = {}
            for i in range(self.n_layers - 1):
                prune_v = {}
                prune_v[0] = tf.get_variable("prune_v%s_0" % i, shape=(hidden_dims[i + 1], 1))
                prune_v[1] = tf.get_variable("prune_v%s_1" % i, shape=(hidden_dims[i + 1], 1))

                prune_Ws_att[i] = prune_v

        # Defining the dis_w matrices according to the rule
        with tf.variable_scope('discriminator', reuse=tf.AUTO_REUSE):
            dis_W = {}
            for i in range(self.n_layers_dis):
                # Take the last two elements from hidden_dims for the first dis_W,
                # then shift by one for each subsequent dis_W
                input_dim = hidden_dims_dis[i]
                output_dim = hidden_dims_dis[i + 1]
                dis_W[i] = tf.get_variable("discriminator_W%s" % i, shape=(input_dim, output_dim))

            # The last discriminator layer connecting to the output with shape (hidden_dims[0], 1)
            dis_W[self.n_layers_dis] = tf.get_variable("discriminator_W%s" % self.n_layers_dis,
                                                       shape=(hidden_dims_dis[-1], 1))

        with tf.variable_scope('cluster', reuse=tf.AUTO_REUSE):
            cluster_layer = tf.get_variable("cluster_layer", shape=(7, hidden_dims[-1]),
                                            initializer=tf.keras.initializers.glorot_normal())

        if self.alpha == 0:
            return W, Ws_att, None, dis_W, cluster_layer
        return W, Ws_att, prune_Ws_att, dis_W, cluster_layer

    def graph_attention_layer(self, A, M, v, layer):

        f1 = tf.matmul(M, v[0])
        f1 = A * f1
        f2 = tf.matmul(M, v[1])
        f2 = A * tf.transpose(f2, [1, 0])
        logits = tf.sparse_add(f1, f2)

        unnormalized_attentions = tf.SparseTensor(indices=logits.indices,
                                                  values=tf.nn.sigmoid(logits.values),
                                                  dense_shape=logits.dense_shape)

        attentions = tf.sparse_softmax(unnormalized_attentions)

        attentions = tf.SparseTensor(indices=attentions.indices,
                                     values=attentions.values,
                                     dense_shape=attentions.dense_shape)

        return attentions