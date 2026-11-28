const form = document.querySelector('#archive-tools');
const search = form.elements.q;
const categories = Array.from(form.querySelectorAll('[name="category"]'));
const tagSelect = form.elements.tag;
const clear = form.querySelector('.archive-clear');
const list = document.querySelector('.archive-list');
const status = document.querySelector('.archive-status');
const empty = document.querySelector('.archive-empty');

function normalize(value) {
  return value.toLowerCase().normalize('NFKD').replace(/\p{M}/gu, '');
}

const tags = new Map();
const articles = Array.from(list.children, (item) => {
  const articleTags = Array.from(item.querySelectorAll('[data-tag]'), (link) => {
    tags.set(link.dataset.tag, link.textContent);
    return link.dataset.tag;
  });

  return {
    item,
    category: item.dataset.category,
    tags: articleTags,
    text: normalize(item.textContent),
  };
});

for (const [value, label] of [...tags].sort((a, b) => a[1].localeCompare(b[1]))) {
  tagSelect.add(new Option(label, value));
}

function applyFilters() {
  const query = search.value.trim();
  const terms = normalize(query).split(/\s+/).filter(Boolean);
  const category = form.elements.category.value;
  const tag = tagSelect.value;
  let count = 0;

  for (const article of articles) {
    const matches = (!category || article.category === category)
      && (!tag || article.tags.includes(tag))
      && terms.every((term) => article.text.includes(term));

    article.item.hidden = !matches;
    count += Number(matches);
  }

  clear.hidden = !query && !category && !tag;
  status.textContent = count === 1 ? '1 article' : `${count} articles`;
  empty.hidden = count !== 0;
}

function readLocation() {
  const params = new URLSearchParams(location.search);
  search.value = params.get('q') || '';
  const category = categories.find((input) => input.value === params.get('category'));
  (category || categories[0]).checked = true;
  const tag = params.get('tag');
  tagSelect.value = tags.has(tag) ? tag : '';
  applyFilters();
}

function updateFilters() {
  const url = new URL(location.href);
  for (const [name, value] of new FormData(form)) {
    if (value.trim()) {
      url.searchParams.set(name, value.trim());
    } else {
      url.searchParams.delete(name);
    }
  }

  if (url.href !== location.href) {
    history.pushState(null, '', url);
  }

  applyFilters();
}

form.addEventListener('submit', (event) => {
  event.preventDefault();
  updateFilters();
});

form.addEventListener('change', (event) => {
  if (event.target !== search) {
    updateFilters();
  }
});

search.addEventListener('input', () => {
  if (!search.value && new URLSearchParams(location.search).has('q')) {
    updateFilters();
  }
});

clear.addEventListener('click', () => {
  form.reset();
  updateFilters();
  search.focus();
});

list.addEventListener('click', (event) => {
  const link = event.target.closest('[data-tag]');
  if (!link || event.button !== 0 || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) {
    return;
  }

  event.preventDefault();
  tagSelect.value = link.dataset.tag;
  updateFilters();
  tagSelect.focus();
});

window.addEventListener('popstate', readLocation);
readLocation();
form.hidden = false;
