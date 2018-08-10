일단 이해한대로 정리해보았습니다.

## Time-series Extreme Event Forecasting with Neural Networks at Uber
> [논문](http://roseyu.com/time-series-workshop/submissions/TSW2017_paper_3.pdf)

1. Data
    * 새로운 도시들이나 특별한 event로부터 오는 data sparsity 문제를 해결하기 위하여, 날씨와 도시 정보를 포함한 부가적인 features를 이용
    * sliding window X (input) and Y (output)
    * Neural net은 unscaled data에 민감하므로, 각 minibatch마다 data를 normalize
    * data de-seasoning보다 de-trending이 더 좋은 결과를 만듦

2. Modeling
    * Model Uncertainty
      * Standard feature extraction + Auto feature extraction (Autoencoder) 
        > Merge via an ensemble technique (averaging or other methods)
      * Autoencoder
        * Input-X => [ENCODER] => Output-X
      * ```
        vals = []
        for r in range(100):
          MSE = model.eval(Input_X, dropout=random(0, 1)) # MSE = 1/n * sum((predict_X - real_X)^2)
          vals.append(MSE)
        mean = np.mean(vals)
        var = np.var(vals)
        sample_input_uncertainty = np.random.normal(mean, var, 1)
        ```
    * Forecast Uncertainty
      * Forecast model
        * Input-X => [PREDICT MODEL] => Output-Y
      * ```
        vals = []
        for r in range(100):
          MSE = model.eval(Input_X, dropout=random(0, 1)) # MSE = 1/n * sum((predict_Y - real_Y)^2)
          vals.append(MSE)
        mean = np.mean(vals)
        var = np.var(vals)
        sample_forecast_uncertainty = np.random.normal(mean, var, 1)
        ```
     * y = predict_y + sample_input_uncertainty + sample_forecast_uncertainty

## Deep and Confident Prediction for Time Series at Uber
> [논문](https://arxiv.org/pdf/1709.01907.pdf)

1. Method
    * f^(W_hat)(*): trained neural network
    * W_hat: model의 fitted parameters
    * y_hat* = f^(W_hat)(x_hat*)
    * Prediction interval
      * [y_hat* - z<sub>a/2</sub>n, y_hat* + z<sub>a/2</sub>n]
      * n를 너무 적게 estimate하면 high false positive rates를 낳는다.
    1. Prediction uncertainty
       * Model uncertainty
       * Model misspecification
       * Inherent noise
    2. Model design
       * Encoder-decoder
       * Prediction network
       * Inference