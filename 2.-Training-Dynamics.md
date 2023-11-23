Through the use of Keras, TensorFlow’s high-level API, streamlines complex tasks such as model training, enabling their execution with minimal code. However, due to complications emerging from the use of an unconventional loss function, high levels of noise within the dataset, and other factors, a considerable amount of customization is necessary to ensure that the models train effectively and in alignment with the project’s objectives. This chapter provides details into how the training process is tailored to this application.

## Custom Training Loop

Normally, training is performed by simply invoking the model.fit() function. With the function, the user can train for a specified number of epochs. Despite its ease of use, the lack of flexibility necessitates the implementation of a custom training loop, which allows precise control of the training process.
 
At the start of training the loss function includes a penalty term to coerce the model into action (i.e. trade at least 5% of the time); and once profitable, this term is removed. This necessitates the use of two functions for calculating the loss (using an if-statement would not work here as they are not compatible with functions decorated with @tf.function). Unlike fit(), which is limited to a single loss function, the custom training loop is designed to switch between them once an epoch’s average loss drops below -0.1. This threshold is intentionally set below zero to serve as a safeguard, ensuring the model does not fall into a state of inactivity. 

Given the stock market’s inherent unpredictability, there is often a weak correlation between the training outcomes and those on and validation set.  In numerous instances, the model is briefly profitable on the validation set, near the start of training, before its performance deteriorates. With the training set consisting of nearly 5 million instances, a considerable number of updates are applied over each epoch; meaning that an intermediate version of the model during an early epoch may generalize the best. The capture this, the first three epochs are divided in four, to create a total of 12 “mini-epochs.” However, since TensorBoard requires each epoch to be represented by an integer number, each mini-epoch is considered as an epoch with the difference being in the number of steps (It is important to note that each batch is processed exactly once over each quartet of mini-epochs). Epochs 13 and higher involve processing the full training set to avoid spending additional time on inference. 

During each training step, Keras starts by calculating the loss before updating the model and finally calculating the metrics. However, since the loss function and most of the metrics are calculated using many of the same intermediate values, this results in inefficiencies due to repeated operations. Conversely, in the custom loop, the loss is determined alongside the metrics in a single function before the model weights are updated, eliminating all unnecessary repetitions. For the loss and metrics, the epoch mean is tracked by updating the corresponding tf.keras.metrics.Mean object at the end of each step. Since the account balance is calculated by exponentiating the mean logarithm of the compounding balance (not the mean itself), a separate function is invoked. 

## Training Phases 

<p float="left">
  <img align="right" src="https://github.com/d-stprix/dl-trade-model-excerpts/blob/main/img/percent_loss.png" width="500" />
</p>

The training process can be divided into three distinct phases as shown in the figure. The percent loss, used in the figure, represents the percentage of the account balance lost per trade (regardless of probability of entering). The cyan points represent the batches/steps, where a full epoch consists of 4862 batches. In addition, the 100 and 500 (exponential moving averages) EMAs are included to clearly demonstrate the improvement over time.  

The typical behavior during each phase follows the description: 
Phase 1: The model is mainly unprofitable with regards to the training set; with the optimizer minimizing the loss by primarily reducing the probability of trading. This probability drops to slightly above 5%, where the penalty term comes into effect. After this point, trades continually increase in profitability.
Phase 2: This phase begins when the penalty term in the loss function is lifted, which corresponds to the epoch’s percent loss dropping below -0.1. It is during this phase that the model improves by the largest amount. This phase continues for 20,000 steps.  
Phase 3: This phase’s beginning is marked by the activation of the learning rate scheduler, which decreases the learning rate. Early stopping is triggered when subsequent epochs fail to yield substantive improvements.   

## Learning Rate Scheduling 

<p float="left">
  <img align="right" src="https://github.com/d-stprix/dl-trade-model-excerpts/blob/main/img/lr_scheduling.png" width="500" />
</p>

It is crucial to find a suitable learning rate for the model to efficiently converge to the optimal solution. A high learning rate accelerates training, but risks overshooting the minimum and may cause training to diverge. Conversely, a low learning rate may slow down training excessively and increases the chance of converging at a local minimum.  Generally, the learning rate is set to drop incrementally after each step or epoch to balance these concerns. In this study, a modified approach is adopted. Through experimentation, 2e-4 was established as the initial learning rate.

Since Smith’s* findings suggests that a cyclical learning rate can enhance performance while shortening the time spent training, a scheduler that exponentially decays the learning rate while introducing oscillations is used. As seen in the figure, this is applied during phase 3. The pattern is best understood by first examining the logarithm of the learning rate, η. This function contains linear and sinusoidal components:

$`\log \eta(t) = -at + b \cos\left(\frac{2\pi t}{P}\right)`$

where a and b are constants that are determined by the desired rate of decay and the oscillation amplitude, t is the timestep and P is the oscillation period. The learning rate’s exponential term is set to decay every s steps as shown:

$`lr_{1_{t}} = lr_{1_{t-1}} \times 2^{\frac{1}{s}}`$

where lr_1 has a starting value of half of the initial learning rate. The sinusoidal term, $`lr_{2_{t}}`$ is used to cause η to oscillate between twice and half of $`lr_{1_{t}}`$. Thus:

$`lr_{2_{t}} = 2 \cos\left(\frac{2\pi(t - t_{\text{start}})}{P}\right)`$

where tstart is the first timestep of phase 3. Finally, η is defined as:

$`\eta_t = lr_{1_{t}} \times lr_{1_{t}}`$

The learning rate scheduling algorithm, which is implemented using the AdjustLR callback, is designed to adjust η at a rate that is proportional to the batch size. In other words, if the batch size is halved then the learning rate decay and oscillation frequency with respect to the timestep are also halved. 

***

*Smith, L. N., "Cyclical Learning Rates for Training Neural Networks," 2017 IEEE Winter Conference on Applications of Computer Vision (WACV), Santa Rosa, CA, 2017, pp. 464-472.

## Early Stopping

<p float="left">
  <img align="right" src="https://github.com/d-stprix/dl-trade-model-excerpts/blob/main/img/early_stopping.png" width="350" />
</p>

Due to the complex loss function and the volatile nature of the stock market, the validation loss does not smoothly decrease until the model starts overfitting. Instead, the performance varies in an unpredictable manner based on the chosen hyperparameters; where it is observed that it drops early on only to drastically improve during later epochs. Therefore, the early stopping mechanism was designed to trigger when the custom loss with respect to the training set lacks substantial improvement between successive epochs; continuing training until the models converge. 
The CustomEarlyStopping callback, as depicted in the figure. is used to implement this algorithm. It begins by waiting until the start epoch, which is set to 14. This prevents training from stopping during the mini-epochs and the first few full epochs. Next, req_loss, the value that the custom loss must drop below, is calculated as follows:

$`req\_loss = \begin{cases} L(1 - a), & L \geq 0 \\ L(1 + a), & L < 0 \end{cases}`$

where L is the current loss and a is the loss factor; which is set to 0.01, indicating a required improvement of 1%. After each successive epoch, the current loss value is compared to req_loss. If the latter is lower, then the wait counter increases; otherwise, it is reset to zero. If the counter reaches the patience value (patience == 2) then early stopping is triggered. 
Under certain circumstances, such as when excessive regularization is applied, the models never become profitable. To save time, the callback halts training if the training percent per trade remains negative after the first 8 mini-epochs. The early stopping mechanism also terminates the process if the training trade probability drops below 0.5%. This indicates that the model learned to become inactive after the penalty term was lifted, leading the percent loss to approach zero.

The callback is also designed to save the best version of the model at the end of training; with best referring to the model weights corresponding to the epoch with the highest validation percent per trade value. The weights are not saved if the model is unprofitable across all epochs. 

## Model Saving and Support for Monte Carlo Dropout

The CustomEarlyStopping callback is also designed to save the best version of the model at the end of training; with best referring to the model weights corresponding to the epoch with the highest validation percent per trade value. Additionally, the model during that epoch must be profitable on the training set and engage in at least 0.5% of the validation trades. The weights are not saved if the model is unprofitable across all epochs. 
Normally, dropout layers are disabled during inference; which is handled automatically as the training argument in the model call default to false. However, for Monte Carlo (MC) Dropout, it’s imperative that dropout layers remain active during inference. The challenge here is that setting training to true also alters the behavior of batch normalization layers, which is not desirable. The solution involves the creation of two models that are nearly identical; where the distinction lies in their dropout layers. The first model uses the ordinary dropout implementation (tf.keras.layers.Dropout) while the second version replaces these layers with MCDropout. This layer subclasses the original dropout layer but is modified to always be active.  During the training phase, the MC-version of the model remains unused. Once training concludes and the model is found to be profitable, the learned weights are transferred to the MC model. Subsequently, both versions are saved, with the latter being identifiable by a ‘mc’ prefix in its filename. This setup allows the backtesting algorithm to run MC dropout by calling the MC model in a loop. 

## Training Visualization

The above figures depicting the learning rate and percent losses were generated by the MetricPlotter callback, which uses Matplotlib to plot the learning rate and percent loss by default, in real time. During initialization, if EMAs are specified, the values corresponding to the individual steps are displayed as points, and the EMAs as solid lines. Otherwise, each step is connected with a solid lines, as is the case for the learning rate graph. To avoid excessive overhead, the graphs are updated once every 500 batches. 
TensorBoard is a powerful tool that provides visualizations for each metric and allows the user to compare various models trained by KerasTuner. Keras’ TensorBoard callback is used to create directory and save logs as training progresses. The user interface is activated by providing terminal commands.  For the sake of convenience, this process is automated by the open_tensorboard() function in helper_funcs.py. The side-by-side comparisons between models shown in the next section are generated using TensorBoard. 