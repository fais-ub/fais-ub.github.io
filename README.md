# Fais Al Huda's portfolio

## Write a Lab Note

1. Copy [the English article template](_templates/lab-note.md) to `_posts/YYYY-MM-DD-short-slug.md`. Use the intended publication date and a unique lowercase slug made of words and hyphens. The slug becomes the permanent URL, `/blog/short-slug/`.
2. Replace the title, one-sentence summary, example tag, and writing prompts. Select one `lab_category` value from the table. Keep tags as a YAML list and reuse existing spellings for recurring tags, such as `LiteRT` and `Model Evaluation`.
3. Preview the draft with the command below. When the article is ready, remove `published: false` and merge the post through the normal GitHub workflow. The Pages build adds it to the archive, category and tag filters, search, and sitemap from that file alone. Archive search covers the title, summary, category, and tag labels.

| Category | `lab_category` |
| --- | --- |
| Computer Vision | `computer-vision` |
| Android & Edge AI | `android-edge-ai` |
| Research Methods | `research-methods` |

The filename date controls archive order. To specify a time, add a `date` field such as `2026-11-28 19:30:00 +0700`. For an Android series installment, add a unique numeric `android_series_order` and, optionally, a short `android_series_title` for navigation. The article uses the summary for its introduction and metadata by default. Use `intro` or `description` to provide custom text.

### Preview locally

With Ruby and Bundler installed, run `bundle install` once. On Windows, RubyInstaller with Devkit provides the tools used by gem dependencies.

```sh
bundle exec jekyll serve --unpublished
```

Open [the local archive](http://localhost:4000/blog/) and check the article link, its category and tags, and a search for a phrase from the summary. Run `bundle exec jekyll build` to generate the public version in `_site/`.
