const explorer = document.querySelector('.benchmark-explorer');
const budgetInput = explorer.querySelector('#benchmark-budget');
const budgetLabel = explorer.querySelector('.benchmark-budget-value');
const plot = explorer.querySelector('.benchmark-plot');
const groups = Array.from(plot.querySelectorAll('[data-metric]'), (group) => ({
  metric: group.dataset.metric,
  output: explorer.querySelector(`[data-budget-result="${group.dataset.metric}"]`),
  models: Array.from(group.querySelectorAll('[data-model]'), (row) => ({
    name: row.dataset.model,
    latency: Number(row.dataset.ms),
  })),
}));

function updateBudget() {
  const budget = budgetInput.valueAsNumber;
  const formattedBudget = `${budget} ms`;
  budgetLabel.textContent = formattedBudget;
  budgetInput.setAttribute('aria-valuetext', formattedBudget);
  plot.style.setProperty('--budget-position', `${budget / Number(budgetInput.max) * 100}%`);

  for (const { metric, output, models } of groups) {
    const withinBudget = models.filter(({ latency }) => latency <= budget);
    if (withinBudget.length === 0) {
      output.textContent = `${metric}: neither model meets the budget.`;
    } else if (withinBudget.length === 1) {
      output.textContent = `${metric}: only ${withinBudget[0].name} meets the budget.`;
    } else {
      output.textContent = `${metric}: both models meet the budget.`;
    }
  }
}

budgetInput.addEventListener('input', updateBudget);
updateBudget();
explorer.querySelector('.benchmark-controls').hidden = false;
