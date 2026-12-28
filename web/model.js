// The same sum scikit-learn does, split up by feature so the page can show each one.
export function predict(model, patient) {
  const parts = {};
  let total = model.intercept;

  for (const { feature, level, mean, scale, weight } of model.terms) {
    let value = patient[feature];
    if (level !== null) value = value === level ? 1 : 0;

    const part = ((value - mean) / scale) * weight;
    parts[feature] = (parts[feature] ?? 0) + part;
    total += part;
  }
  return { risk: 1 / (1 + Math.exp(-total)), parts };
}
