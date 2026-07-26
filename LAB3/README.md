# Lab 3 – Neural Network - MLP
**Student Report**

This repository contains the completion of Lab 3, focusing on Multi-Layer Perceptrons (MLP), Time-Series Forecasting, and Recurrent Neural Networks (RNN), as derived from Marsland's "Machine Learning: An Algorithmic Perspective". All interactive code and results can be found in `lab3.ipynb`.

---

## 1. Time-Series Forecasting on PNOz.dat (Section 4.4.4)

### Objective
To reproduce the time-series forecasting experiment from Section 4.4.4 using the Palmerston North Ozone dataset (`PNOz.dat`) and evaluate if the generated predictions align with Figure 4.16.

### Methodology & Results
- **Data Preparation**: The data was normalized by subtracting the mean and dividing by the maximum. We created input vectors using a time-delay embedding where the delay $\tau = 2$ and the dimension $k = 3$. 
- **Model Construction**: We trained a standard MLP with a single hidden layer (6 nodes, sigmoid activation) and a linear output layer optimized for sum-of-squares error regression.
- **Training**: Using standard backpropagation with momentum, the network was trained over 5,000 iterations using early stopping evaluated on a held-out validation set.
- **Evaluation**: Evaluated on the last 400 points of the dataset, the MLP achieved a Test Mean Squared Error (MSE) of `0.033`. This significantly outperformed a naive persistence baseline (MSE: `0.048`) and effectively traced the underlying target data, successfully reproducing the behavior seen in Figure 4.16.

---

## 2. Power Company Demand Prediction Problem

### Objective
Apply the knowledge gained from the time-series forecasting experiment to formulate a strategy for predicting electricity demand for a local power company. 

### Answers to Proposed Questions
**a. MLP Prediction Strategy and Parameters**
We can treat this as a supervised learning regression problem using an MLP and time-delay embeddings. The network would take the historical daily demands of the previous $k$ days as input and have an output layer with 5 linear nodes to predict the next 5 days simultaneously. 
*   **Sensible Parameters**:
    *   **Delay ($\tau$)**: 1. Daily usage naturally flows sequentially.
    *   **Window Size ($k$)**: 7 or 14 days, to effectively capture strong weekly seasonality (weekdays vs. weekends).
    *   **Network Architecture**: 1 hidden layer with ~10-20 non-linear activation nodes (e.g., sigmoid or ReLU) and a linear output layer for regression.
    *   **Preprocessing**: Min-max normalization, translating the 80–400 demand bounds to a scale of 0 to 1.

**b. Incorporating Weather Forecasts**
Weather has a profound impact on electricity consumption (e.g., heating/cooling). We could easily incorporate this data by appending the two estimated temperature variables (daytime and nighttime) as additional normalized features in the input vector. For example, if $k=7$, the input vector would expand to 9 total nodes (7 historical demand + 2 weather features).

**c. Evaluation of System Efficacy**
*   **Successes**: The system would work quite well for routine, baseline energy forecasting because usage strictly correlates with recent consumption trends, weekly cycles, and weather patterns.
*   **Limitations**: It would fail to predict anomalies or demand spikes unseen in the generalized training distribution. Examples include unprecedented major weather disasters, macro societal shifts, or unscheduled local events (factory shutdowns, major sporting events), unless specific features representing these anomalies are explicitly encoded.

---

## 3. Two-Hidden-Layer MLP Implementation

### Objective
Modify the standard MLP to incorporate a second hidden layer, derive the gradient updates, and evaluate it on the Pima Indians Diabetes Dataset.

### Methodology & Results
- **Implementation**: The MLP was extended to `MLP2`, introducing a new weight matrix (`weights2`) between the first and second hidden layers, and shifting the output connections to `weights3`. 
- **Backpropagation**: During training, the error gradient at the output layer (`deltao`) is backpropagated to the second hidden layer (`deltah2`). Then, `deltah2` is backpropagated to compute the error gradient at the first hidden layer (`deltah1`). The weights are subsequently updated based on these localized error terms.
- **Experimentation**: The Pima Indians dataset was loaded and preprocessed using zero-mean, unit-variance standardization. Using a 50/50 split (sampling alternate rows), the `MLP2` (architected with 8 and 4 nodes in the two hidden layers) was trained. 
- **Evaluation**: The network successfully trained with early stopping, resulting in an accurate binary classification confusion matrix and demonstrating successful gradient propagation across the multiple layers.

---

## 4. Simple Recurrent Network (SRN) Implementation

### Objective
Modify the MLP to function as a Recurrent Neural Network (RNN) by feeding the output at time $t$ back into the network as input at time $t+1$. Test it against the Palmerston North Ozone data.

### Methodology & Results
- **Implementation**: We implemented a sequence-based forward pass simulating a Jordan-style Simple Recurrent Network. The output generated from time step $t-1$ (the "context") is concatenated alongside the standard input features at time $t$ before passing through the hidden layer. 
- **Training**: Because of the recurrent dependency, the forward pass iterates sequentially through the data points. Gradients were calculated using an approximate backpropagation algorithm appropriate for simple context-based SRNs.
- **Experimentation**: The RNN was tested on the same Palmerston North Ozone dataset (`PNOz.dat`) utilizing the exact $\tau=2$ and $k=3$ structures. The context integration succeeded, allowing the network to leverage its own generated predictions to accurately trace the time-series trajectory, matching the performance benchmarks established by the standard MLP.
