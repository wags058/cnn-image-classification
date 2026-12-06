# Deep Learning and the Multiclassification of Weed Species

**CSCI 441/541 – Neural Networks and Deep Learning**  
Final Report · December 4, 2026

## Group Contributions

| Team member | Contribution |
| --- | --- |
| Samyog Ucchai | Experimental Design |
| Connor St. Aubin | Introduction, Background, and References |
| Robert Younglove | Discussion and Conclusion |
| Stephen Wagner | Experiment Procedure and Results |

## 1. Introduction

This project uses deep learning to classify weeds from photographs taken in natural environments. The task is to assign each image to one of eight target weed species or to a negative class when none of the target species is present. Field images make this difficult because lighting changes, surrounding plants can look similar to the target weed, and leaves or stems may be partly hidden. Reliable image classification could help farmers and land managers locate weeds for targeted treatment. A model with fewer parameters could also be easier to deploy on equipment with limited memory.

We compare three models on the DeepWeeds dataset using accuracy on held-out test images. We first test whether a basic custom convolutional neural network (CNN) can score no more than five percentage points below ResNet50 when both models are trained from scratch. We then compare the basic CNN with a version that adds 30% dropout and random horizontal flips during training. Dropout temporarily disables some activations during training, while flipping exposes the model to mirrored views of the same plants. This comparison measures the combined effect of both changes on test accuracy.

## 2. Background

Olsen et al. (2019) introduced DeepWeeds, a dataset of 17,509 labeled color photographs collected at eight sites in northern Australia. The authors evaluated Inception-v3 and ResNet50 and reported mean classification accuracies of 95.1% and 95.7%, respectively, across five folds. They started with ImageNet-pretrained weights and used data augmentation, including changes in orientation and brightness. Their training pipeline cropped augmented images to 224 by 224 pixels. The accompanying GitHub repository provides the training code and links to the dataset (Olsen, n.d.).

Our experiment uses the same dataset with a different training setup. We train from random initialization on 128-by-128-pixel images for 50 epochs and use a single 60/20/20 training, validation, and test split. The published accuracies provide context for what the dataset supports under the original protocol. Our five-point target is based on the ResNet50 model trained and tested alongside our custom CNNs.

## 3. Experiment Design

The experiment was designed to compare the classification accuracy of three deep learning models using the DeepWeeds dataset. The following two research questions were investigated:

**RQ1:** Can a custom CNN with approximately 288,169 parameters achieve test accuracy no more than five percentage points below ResNet50 when both models are trained from scratch?

**RQ2:** How does the combined addition of dropout and horizontal flipping affect the classification accuracy of the custom CNN compared to the original custom CNN?

The DeepWeeds dataset contains 17,509 labeled RGB images collected in natural Australian environments. It consists of nine classes, including eight weed species and one negative class. Images vary in lighting, backgrounds, vegetation, and partial obstruction. The uneven class distribution may also affect model performance.

The dataset was divided into 60% training, 20% validation, and 20% testing. All images were resized to 128 × 128 pixels, and pixel values were normalized to a range of 0 to 1 by dividing them by 255. A random seed of 42 was used to improve reproducibility.

The Basic Custom CNN consisted of three convolutional blocks, each containing two convolutional layers with 3 × 3 kernels and ReLU activation, followed by 2 × 2 max pooling. The blocks used 32, 64, and 128 filters, respectively. Global average pooling was followed by a nine-class softmax output layer.

The Modified Custom CNN used the same architecture but added a 50% probability of randomly flipping an image horizontally during training and a dropout rate of 0.30 after global average pooling. Both custom CNNs contained 288,169 parameters. ResNet50 contained 23,606,153 parameters and used residual connections, global average pooling, and a nine-class softmax output layer without pretrained weights.

All three models used 50 epochs, a batch size of 32, the Adam optimizer with a learning rate of 0.001, and sparse categorical cross-entropy loss. ResNet50 served as the accuracy baseline for both custom CNNs, while the Basic Custom CNN served as the baseline for evaluating dropout and horizontal flipping. Classification accuracy on unseen test images was the main evaluation metric.

## 4. Experiment Procedure

We conducted the experiment using Python version 3.12.3 and TensorFlow version 2.21.0 using Ubuntu 24.04 as a Windows Subsystem for Linux. Models were trained on an NVIDIA GeForce RTX 4070 Ti GPU with 12 GB of VRAM. Following the training settings and data preparation defined in Section 3 on Experiment Design, we trained each model (Basic Custom CNN, Modified Custom CNN, and ResNet50) from randomly initialized weights. Each model was trained for 50 epochs and validated after each epoch. After training and validation, we tested each model on the unseen test set to evaluate test accuracy and saved the results to a JSON file for analysis.

## 5. Results

The results were evaluated against our research questions (RQs), described in Section 3, Experiment Design. Test accuracies are presented in Table 1 and Figure 1. For RQ1, the Basic Custom CNN achieved 82.41% test accuracy compared with ResNet50’s 66.28%, exceeding ResNet50 by 16.13 percentage points. This result met the proposed target of performing no more than five percentage points below ResNet50. For RQ2, the Modified Custom CNN, using dropout and random horizontal flips, achieved 82.70% test accuracy compared with the Basic Custom CNN’s 82.41%, making an improvement of 0.29 percentage points.

![Bar chart comparing test accuracy: Basic Custom CNN 82.41%, Modified Custom CNN 82.70%, and ResNet50 66.28%.](assets/test_accuracy.png)

*Figure 1: Comparison of test accuracies for all three models on DeepWeeds.*

**Table 1: Test accuracies of all three models on the DeepWeeds dataset.**

| Model | Test Accuracy |
| --- | ---: |
| Basic Custom CNN | 82.41% |
| Modified Custom CNN | 82.70% |
| ResNet50 | 66.28% |

The final training accuracy of ResNet50 was 98.10%, compared with a 66.45% final validation accuracy. The Basic Custom CNN achieved a final training accuracy of 96.77% and a final validation accuracy of 82.84%. The Modified Custom CNN achieved a similar final validation accuracy of 83.92% and a final training accuracy of 87.35% (see Table 2).

**Table 2: Final training and validation accuracies for all three models after 50 epochs.**

| Model | Final Training Accuracy | Final Validation Accuracy |
| --- | ---: | ---: |
| Basic Custom CNN | 96.77% | 82.84% |
| Modified Custom CNN | 87.35% | 83.92% |
| ResNet50 | 98.10% | 66.45% |

## 6. Discussion of Results

For RQ1, the Basic Custom CNN exceeded ResNet50's test accuracy by 16.13 percentage points, meeting the proposed target. This shows that the smaller model was effective under our shared training configuration. It does not establish that the custom architecture is generally superior to ResNet50.

ResNet50's 98.10% training accuracy and 66.45% validation accuracy produced a gap of 31.65 percentage points (see Table 3), suggesting substantial overfitting. Its performance on training images did not carry over to unseen images. The larger architecture may require different training settings or additional regularization, but our experiment did not isolate the cause.

**Table 3: Final training minus validation accuracy gaps after 50 epochs (percentage points).**

| Model | Training minus validation (percentage points) |
| --- | ---: |
| Basic Custom CNN | 13.93 |
| Modified Custom CNN | 3.43 |
| ResNet50 | 31.65 |

Olsen et al. (2019) used ImageNet pretraining, extensive augmentation, and validation-based training adjustments. These differences may help explain their higher reported accuracy. Our experiment instead compared randomly initialized models under fixed settings, which were not individually optimized for each architecture.

For RQ2, adding dropout and horizontal flips improved test accuracy by 0.29 percentage points. This small improvement occurred in one run and cannot establish a consistent benefit or distinguish the individual effects of the two changes. Although the modified CNN had the smallest training-validation gap, its training accuracy was measured with dropout and augmentation active, so the gaps are not directly comparable.

The single dataset split, one run per model, and uneven class distribution limit generalization of these findings. Overall accuracy also does not show how reliably each weed species was identified.

## 7. Conclusion

Both custom CNNs exceeded the ResNet50 baseline under the tested conditions, while dropout and horizontal flips provided a small combined improvement. The results support the feasibility of a compact CNN for this task, without demonstrating universal superiority over ResNet50. Future work could repeat the experiments with different random seeds, evaluate individual classes, tune ResNet50 using validation performance, and test dropout and horizontal flips separately.

## References

Olsen, A. (n.d.). *DeepWeeds* [Dataset and source code]. GitHub. https://github.com/AlexOlsen/DeepWeeds

Olsen, A., Konovalov, D. A., Philippa, B., Ridd, P., Wood, J. C., Johns, J., Banks, W., Girgenti, B., Kenny, O., Whinney, J., Calvert, B., Rahimi Azghadi, M., & White, R. D. (2019). DeepWeeds: A multiclass weed species image dataset for deep learning. *Scientific Reports, 9*, Article 2058. https://doi.org/10.1038/s41598-018-38343-3

## Repository Files

| File | Purpose |
| --- | --- |
| `basic_custom_cnn.ipynb` | Basic custom CNN: training, evaluation, and saving results. |
| `modified_custom_cnn.ipynb` | Custom CNN with dropout and random horizontal flips. |
| `resnet50.ipynb` | ResNet50 trained from scratch. |
| `basic_custom_cnn_results.json` | Basic CNN settings, training history, and test results. |
| `modified_custom_cnn_results.json` | Modified CNN settings, training history, and test results. |
| `resnet50_results.json` | ResNet50 settings, training history, and test results. |
| `assets/test_accuracy.png` | Test accuracy chart shown in this report. |

## Running the Notebooks

1. Open the project in VS Code with notebook support or in Jupyter.
2. Select a Python environment containing TensorFlow, TensorFlow Datasets, NumPy, Pillow, and an IPython kernel. The experiment environment is described in Section 4. GPU execution requires a working TensorFlow GPU setup.
3. Open each notebook and run its cells from top to bottom. TensorFlow Datasets downloads DeepWeeds when it is first needed.
4. Each notebook builds and trains its model, evaluates the held-out test set, and saves a `.keras` model and a results `.json` file in the working directory.

The notebooks use the same dataset split and training configuration. Running them again retrains the models and overwrites their output files. Back up the supplied JSON files first if you want to preserve the reported experiment results. Exact numerical results may vary between runs or environments.

The trained `.keras` files are kept locally and excluded from the repository using `.gitignore`. The dataset is downloaded through TensorFlow Datasets rather than stored in this repository.
