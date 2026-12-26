"use strict";

// Browser inference uses the actual stored least-squares coefficients.
// No new observations, labels or training results are generated.
globalThis.HydrogelPrediction = (() => {
  function predictionsAt(parameters, concentration, frequency) {
    const logFrequency = Math.log10(frequency);
    const features = {
      crosslinker_M: concentration,
      frequency_Hz: frequency,
      "log10(frequency_Hz)": logFrequency,
      "crosslinker_M^2": concentration ** 2,
      "crosslinker_M * log10(frequency_Hz)": concentration * logFrequency,
      "log10(frequency_Hz)^2": logFrequency ** 2,
    };
    return parameters.map(row => {
      const predicted = row.feature_names.reduce((sum, term, index) => sum + row.coefficients[index] * features[term], row.intercept_S);
      if (!Number.isFinite(predicted)) throw new Error("입력값에서 유한한 예측값을 계산할 수 없습니다.");
      return {split_method: row.split_method, model: row.model, predicted_conductance_S: predicted};
    });
  }

  function predict(data, concentration, frequency) {
    if (!Number.isFinite(concentration) || concentration < 0) throw new Error("가교제 농도는 0 이상의 유한한 숫자여야 합니다.");
    if (!Number.isFinite(frequency) || frequency <= 0) throw new Error("주파수는 0보다 큰 유한한 숫자여야 합니다.");
    const predictions = predictionsAt(data.parameters, concentration, frequency);
    const conditions = {};
    for (const [method, domain] of Object.entries(data.domains)) {
      const concentrations = domain.concentrations;
      if (concentration < Math.min(...concentrations) || concentration > Math.max(...concentrations)
          || frequency < domain.min_frequency || frequency > domain.max_frequency) {
        conditions[method] = "학습 범위 외삽";
      } else {
        conditions[method] = concentrations.includes(concentration) ? "학습 농도 범위" : "농도 보간";
      }
    }
    const domains = Object.values(data.domains);
    const minimum = Math.min(frequency, ...domains.map(domain => domain.min_frequency));
    const maximum = Math.max(frequency, ...domains.map(domain => domain.max_frequency));
    const logMin = Math.log10(minimum), logMax = Math.log10(maximum);
    const frequencies = [minimum, maximum, frequency];
    for (let i = 1; i < 80; i++) frequencies.push(10 ** (logMin + (logMax - logMin) * i / 80));
    const frequencyGrid = Array.from(new Set(frequencies)).sort((a, b) => a - b);
    const curves = predictions.map(row => ({split_method: row.split_method, model: row.model, predictions_S: []}));
    for (const f of frequencyGrid) {
      predictionsAt(data.parameters, concentration, f).forEach((row, index) => curves[index].predictions_S.push(row.predicted_conductance_S));
    }
    return {predictions, conditions, frequency_Hz: frequencyGrid, curves};
  }

  return {predict};
})();
