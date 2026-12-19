---
title: Writing
label: Writing
permalink: /writing/
redirect_from:
  - /journals/
  - /journals.html
lede: Notes on statistics, mostly, written to understand things properly.
---

<section class="row section-start">
  <div class="margin"></div>
  <div class="body">
    <ul class="post-list">
      {% for post in site.posts %}
      <li>
        <a href="{{ post.url | relative_url }}">{{ post.title }}</a>
        <time class="label" datetime="{{ post.date | date_to_xmlschema }}">{{ post.date | date: "%-d %b %Y" }}</time>
      </li>
      {% endfor %}
    </ul>
  </div>
</section>
