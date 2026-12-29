PY ?= python3
FIGDIR := figures
SCRIPTS := $(sort $(wildcard $(FIGDIR)/fig*.py))

.PHONY: all figures guide gallery site test check clean

all: figures guide gallery site

figures:
	$(PY) tools/verify_all.py --render

check: figures
	@n=$$(ls $(FIGDIR)/fig[0-9]*.png | wc -l); \
	 echo "rendered PNGs: $$n of $(words $(SCRIPTS))"; \
	 test $$n -eq $(words $(SCRIPTS))
	@n=$$(ls $(FIGDIR)/fig[0-9]*.pdf | wc -l); \
	 echo "rendered PDFs: $$n of $(words $(SCRIPTS))"; \
	 test $$n -eq $(words $(SCRIPTS))

test:
	$(PY) -m pytest

guide:
	cd $(FIGDIR) && $(PY) build_guide.py

gallery:
	$(PY) tools/make_gallery.py

site:
	$(PY) tools/build_site.py

clean:
	rm -f $(FIGDIR)/fig[0-9]*.png $(FIGDIR)/fig[0-9]*.pdf
	rm -rf $(FIGDIR)/thumbs _site
	rm -f $(FIGDIR)/figure_guide.aux $(FIGDIR)/figure_guide.log \
	      $(FIGDIR)/figure_guide.out $(FIGDIR)/figure_guide.toc
