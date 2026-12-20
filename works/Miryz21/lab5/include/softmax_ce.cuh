// Lab 5: устойчивые softmax/cross-entropy по логитам с backward.

#ifndef LAB5_SOFTMAX_CE_CUH_
#define LAB5_SOFTMAX_CE_CUH_

#include <cstddef>

// Forward: построчный логит-loss с вычитанием максимума:
// loss_i = logsumexp(logits_i) - logits_i[label_i]; без усреднения —
// усреднение по батчу делает вызывающая сторона (sum(row_loss)/batch).
int SoftmaxCrossEntropyForward(const float *logits, const int *labels,
                               std::size_t batch, std::size_t n,
                               float *row_loss);

// Backward: dlogits[i, j] = (softmax[i, j] - onehot(label_i)) / batch —
// объединённый backward softmax/cross-entropy, якобиан не материализуется.
int SoftmaxCrossEntropyBackward(const float *logits, const int *labels,
                                std::size_t batch, std::size_t n,
                                float *dlogits);

#endif  // LAB5_SOFTMAX_CE_CUH_