# Verified References (`REFERENCES.md`)

All bibliographic entries listed below are verified either from the repository's original M.Tech dissertation synopsis (`MTech_Synopsis_01_Pneumonia_Detection.pdf`, Refs. `[1]`–`[7]`) or directly against primary literature records for the datasets, architectures, loss functions, optimization algorithms, calibration techniques, explainability mechanisms, and shortcut-learning diagnostics used in this study. No unverified page ranges, DOIs, or citation metadata have been fabricated.

---

## Primary Clinical Datasets & Benchmarks

1. **Kermany Pediatric Chest X-Ray Dataset:**
   Kermany, D. S., Goldbaum, M., Cai, W., Valentim, C. C. S., Liang, H., Baxter, S. L., McKeown, A., Yang, G., Wu, X., Yan, F., et al. (2018). Identifying Medical Diagnoses and Treatable Diseases by Image-Based Deep Learning. *Cell*, 172(5), 1122–1131. (`Mendeley DOI: 10.17632/rscbjbr9sj.2`; HuggingFace mirror: `hf-vision/chest-xray-pneumonia`).

2. **CheXNet (Chest Radiograph Pneumonia Baseline):**
   Rajpurkar, P., Irvin, J., Zhu, K., Yang, B., Mehta, H., Duan, T., Ding, D., Bagul, A., Langlotz, C., Shpanskaya, K., Lungren, M. P., & Ng, A. Y. (2017). CheXNet: Radiologist-Level Pneumonia Detection on Chest X-Rays with Deep Learning. *arXiv preprint* `arXiv:1711.05225`.

3. **NIH ChestX-ray8 / ChestX-ray14:**
   Wang, X., Peng, Y., Lu, L., Lu, Z., Bagheri, M., & Summers, R. M. (2017). ChestX-ray8: Hospital-Scale Chest X-Ray Database and Benchmarks on Weakly-Supervised Classification and Localization of Common Thorax Diseases. In *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*, pp. 2097–2106.

4. **Lightweight CNN for Pneumonia Detection:**
   Stephen, O., Sain, M., Maduh, U. J., & Jeong, D.-U. (2019). An Efficient Deep Learning Approach to Pneumonia Classification in Healthcare. *Journal of Healthcare Engineering*, 2019, Article ID 4180949.

5. **Transfer Learning for Pneumonia Chest X-Rays:**
   Rahman, T., Chowdhury, M. E. H., Khandakar, A., Islam, K. R., Islam, K. F., Mahbub, Z. B., Kadir, M. A., & Kashem, S. (2020). Transfer Learning with Deep Convolutional Neural Network (CNN) for Pneumonia Detection using Chest X-ray. *Applied Sciences*, 10(9), 3233.

6. **RSNA Pneumonia Detection Challenge:**
   Shih, G., Wu, C. C., Halabi, S. S., Kohli, M. D., Prevedello, L. M., Cook, T. S., et al. (2019). Augmenting the National Institutes of Health Chest Radiograph Dataset with Expert Annotations of Possible Pneumonia. *Radiology: Artificial Intelligence*, 1(1), e180041.

7. **CheXpert Dataset & Uncertainty Labels:**
   Irvin, J., Rajpurkar, P., et al. (2019). CheXpert: A Large Chest Radiograph Dataset with Uncertainty Labels and Expert Comparison. In *Proceedings of the Thirty-Third AAAI Conference on Artificial Intelligence (AAAI)*.

8. **IEEE8023 COVID-19 Image Data Collection:**
   Cohen, J. P., Morrison, P., & Dao, L. (2020). COVID-19 Image Data Collection. *arXiv preprint* `arXiv:2003.11597`; expanded follow-up: Cohen, J. P., Morrison, P., Dao, L., Roth, K., Duong, T. Q., & Ghassemi, M. (2020). COVID-19 Image Data Collection: Prospective Predictions Are the Future. *arXiv preprint* `arXiv:2006.11988` (Repository: `https://github.com/ieee8023/covid-chestxray-dataset`).

9. **MIMIC-CXR Database (Restricted Benchmark Reference):**
   Johnson, A. E. W., Pollard, T. J., et al. (2019). MIMIC-CXR, a de-identified publicly available database of chest radiographs with free-text reports. *Scientific Data* (Nature Portfolio), 2019. (Access requires PhysioNet credentialing, CITI training, and a signed Data Use Agreement at `https://physionet.org/content/mimic-cxr/2.0.0/`).

---

## Core Neural Architectures, Regularization & Optimization

10. **Batch Normalization:**
    Ioffe, S., & Szegedy, C. (2015). Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift. In *Proceedings of the 32nd International Conference on Machine Learning (ICML)*, pp. 448–456.

11. **Standard Dropout:**
    Srivastava, N., Hinton, G., Krizhevsky, A., Sutskever, I., & Salakhutdinov, R. (2014). Dropout: A Simple Way to Prevent Neural Networks from Overfitting. *Journal of Machine Learning Research (JMLR)*, 15, 1929–1958.

12. **SpatialDropout2D:**
    Tompson, J., Goroshin, R., Jain, A., LeCun, Y., & Bregler, C. (2015). Efficient Object Localization Using Convolutional Networks. In *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*.

13. **Residual Networks (ResNet):**
    He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep Residual Learning for Image Recognition. In *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*.

14. **Densely Connected Convolutional Networks (DenseNet):**
    Huang, G., Liu, Z., van der Maaten, L., & Weinberger, K. Q. (2017). Densely Connected Convolutional Networks. In *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*.

15. **EfficientNet:**
    Tan, M., & Le, Q. V. (2019). EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks. In *Proceedings of the 36th International Conference on Machine Learning (ICML)*.

16. **Focal Loss:**
    Lin, T.-Y., Goyal, P., Girshick, R., He, K., & Dollár, P. (2017). Focal Loss for Dense Object Detection. In *Proceedings of the IEEE International Conference on Computer Vision (ICCV)*.

17. **Label Smoothing Regularization:**
    Szegedy, C., Vanhoucke, V., Ioffe, S., Shlens, J., & Wojna, Z. (2016). Rethinking the Inception Architecture for Computer Vision. In *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*.

18. **RMSprop Optimizer:**
    Tieleman, T., & Hinton, G. (2012). Lecture 6.5—RMSProp: Divide the gradient by a running average of its recent magnitude. *COURSERA: Neural Networks for Machine Learning*.

19. **Cosine Annealing Learning Rate Schedule (SGDR) & Decoupled Weight Decay (AdamW):**
    Loshchilov, I., & Hutter, F. (2017). SGDR: Stochastic Gradient Descent with Warm Restarts. In *International Conference on Learning Representations (ICLR)*.
    Loshchilov, I., & Hutter, F. (2019). Decoupled Weight Decay Regularization. In *International Conference on Learning Representations (ICLR)*.

---

## Explainability, Calibration & Shortcut-Learning Diagnostics

20. **Grad-CAM Explainability:**
    Selvaraju, R. R., Cogswell, M., Das, A., Vedantam, R., Parikh, D., & Batra, D. (2017). Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization. In *Proceedings of the IEEE International Conference on Computer Vision (ICCV)*.

21. **Expected Calibration Error & Temperature Scaling:**
    Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017). On Calibration of Modern Neural Networks. In *Proceedings of the International Conference on Machine Learning (ICML)*.

22. **Radiographic Shortcut Learning Diagnostics:**
    DeGrave, A. J., Janizek, J. D., & Lee, S.-I. (2021). AI for radiographic COVID-19 detection selects shortcuts over signal. *Nature Machine Intelligence*.
