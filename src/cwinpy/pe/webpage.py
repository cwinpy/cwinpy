import html
import os
from pathlib import Path
from typing import Union

from .peutils import set_formats

PULSAR_HEADER_FORMATS = {
    "F0": {
        "html": r"\(f_{\rm rot}\) (Hz)",
        "ultablename": "F0ROT",
        "tooltip": "The rotation frequency of the pulsar",
        "formatter": set_formats(name="F0ROT", type="html", dp=2),
    },
    "2F0": {
        "html": r"\(f_{\rm gw}\,[2f_{\rm rot}]\) (Hz)",
        "ultablename": "F0ROT",
        "tooltip": (
            "The gravitational wave frequency assuming emission from the "
            "<i>l</i>=<i>m</i>=2 mass quadrupole (twice the rotation frequency)"
        ),
        "formatter": lambda x: set_formats(name="F0ROT", type="html", dp=2)(2 * x),
    },
    "F1": {
        "html": r"\(\dot{f}_{\rm rot}\) (Hz/s)",
        "ultablename": "F1ROT",
        "tooltip": (
            "The intrinsic first derivative of the rotation frequency "
            "(i.e., the spin-down rate)"
        ),
        "formatter": set_formats(name="F1ROT", type="html", dp=2, scinot=True),
    },
    "DIST": {
        "html": "distance (kpc)",
        "ultablename": "DIST",
        "tooltip": "The distance to the pulsar",
        "formatter": set_formats(name="DIST", type="html", dp=1),
    },
    "SDLIM": {
        "html": r"\(h_0\) spin-down limit",
        "ultablename": "SDLIM",
        "tooltip": (
            "The inferred spin-down limit assuming a fiducial moment of "
            "inertia of 10<sup>38</sup> kg m<sup>2</sup>"
        ),
        "formatter": set_formats(name="SDLIM", type="html", dp=1, scinot=True),
    },
}


RESULTS_HEADER_FORMATS = {
    "H0": {
        "html": r"\(h_0^{95\%}\) upper limit",
        "htmlshort": r"\(h_0^{{95\%}}\)",
        "tooltip": (
            "Upper limit on the gravitational wave amplitude for a rigidly "
            "rotating triaxial source"
        ),
        "ultablename": "H0_{}_95%UL",
        "formatter": set_formats(name="H0", type="html", dp=1, scinot=True),
        "highlight": "most constraining amplitude upper limit",
    },
    "ELL": {
        "html": r"\(\varepsilon^{95\%}\) upper limit",
        "htmlshort": r"\(\varepsilon^{{95\%}}\)",
        "tooltip": (
            "Upper limit on the fiducial neutron star ellipticity for a "
            "rigidly rotating triaxial source: |<i>I</i><sub>xx</sub> - "
            "<i>I</i><sub>yy</sub>| / <i>I</i><sub>zz</sub>"
        ),
        "ultablename": "ELL_{}_95%UL",
        "formatter": set_formats(name="ELL", type="html", dp=1, scinot=True),
        "highlight": "most constraining ellipticity upper limit",
    },
    "Q22": {
        "html": r"\(Q_{22}^{95\%}\) upper limit (kg m<sup>2</sup>)",
        "htmlshort": r"\(Q_{{22}}^{{95\%}}\) kg m<sup>2</sup>",
        "tooltip": ("Upper limit on the <i>l</i>=<i>m</i>=2 mass quadrupole moment"),
        "ultablename": "Q22_{}_95%UL",
        "formatter": set_formats(name="Q22", type="html", dp=1, scinot=True),
    },
    "SDRAT": {
        "html": r"\(h_0^{95\%}\,/\,h_0^{\rm spin-down}\)",
        "htmlshort": r"spin-down ratio \(h_0^{95\%}\,/\,h_0^{\rm sd}\)",
        "tooltip": (
            "Ratio of the observed gravitational wave amplitude upper limit "
            "to the inferred spin-down limit assuming a fiducial moment of "
            "inertia of 10<sup>38</sup> kg m<sup>2</sup>"
        ),
        "ultablename": "SDRAT_{}_95%UL",
        "formatter": set_formats(name="SDRAT", type="html"),
        "highlight": "smallest spin-down ratio",
    },
    "C21": {
        "html": r"\(C_{21}^{95\%}\) upper limit",
        "htmlshort": r"\(C_{{21}}^{{95\%}}\)",
        "tooltip": "Upper limit on the amplitude of the <i>l</i>=2, <i>m</i>=1 mode",
        "ultablename": "C21_{}_95%UL",
        "formatter": set_formats(name="C21", type="html", dp=1, scinot=True),
        "highlight": "most constraining C<sub>21</sub> upper limit",
    },
    "C22": {
        "html": r"\(C_{22}^{95\%}\) upper limit",
        "htmlshort": r"\(C_{{22}}^{{95\%}}\)",
        "tooltip": "Upper limit on the amplitude of the <i>l</i>=2, <i>m</i>=2 mode",
        "ultablename": "C22_{}_95%UL",
        "formatter": set_formats(name="C22", type="html", dp=1, scinot=True),
        "highlight": "most constraining C<sub>22</sub> upper limit",
    },
    "SNR": {
        "html": r"Optimal signal-to-noise ratio \(\rho\)",
        "htmlshort": r"\(\rho\)",
        "tooltip": (
            "The optimal matched-filter signal-to-noise ratio of the maximum "
            "a-posteriori source parameters"
        ),
        "ultablename": "SNR_{}",
        "formatter": set_formats(name="SNR", type="html", dp=1, sf=2),
        "highlight": "largest signal-to-noise ratio",
    },
    "ODDSSVN": {
        "html": r"\(\log{}_{10} \mathcal{O}\) signal vs. noise",
        "htmlshort": r"\(\log{}_{10} \mathcal{O}_{\rm SvN}\)",
        "tooltip": (
            "The odds of the data containing a coherent signal versus the "
            "data containing purely noise"
        ),
        "ultablename": "ODDSSVN_{}",
        "formatter": set_formats(name="ODDS", type="html", dp=1, sf=2),
        "highlight": "largest signal versus noise odds",
    },
    "ODDSCVI": {
        "html": r"\(\log{}_{10} \mathcal{O}\) coherent vs. incoherent",
        "htmlshort": r"\(\log{}_{10} \mathcal{O}_{\rm CvI}\)",
        "tooltip": (
            "The odds that the data contain a coherent signal versus the "
            "data containing incoherent signals <i>or</i> noise"
        ),
        "ultablename": "ODDSCVI",
        "formatter": set_formats(name="ODDS", type="html", dp=1, sf=2),
        "highlight": (
            "largest coherent signal versus incoherent signal <i>or</i> noise odds"
        ),
    },
}


# CSS and JavaScript includes (Bootstrap 4, MathJax 3, Fancybox 5, and CWInPy assets)
SCRIPTS_AND_CSS = """\
    <link rel="stylesheet" href="https://maxcdn.bootstrapcdn.com/bootstrap/4.1.3/css/bootstrap.min.css">
    <link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/4.7.0/css/font-awesome.min.css">
    <link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/@fancyapps/ui@5.0/dist/fancybox/fancybox.css">
    <link rel="stylesheet" href="../css/cwinpy.css">
    <script src="https://ajax.googleapis.com/ajax/libs/jquery/3.3.1/jquery.min.js"></script>
    <script src="https://cdnjs.cloudflare.com/ajax/libs/popper.js/1.14.3/umd/popper.min.js"></script>
    <script src="https://maxcdn.bootstrapcdn.com/bootstrap/4.1.3/js/bootstrap.min.js"></script>
    <script id="MathJax-script" async src="https://cdn.jsdelivr.net/npm/mathjax@3.0.1/es5/tex-mml-chtml.js"></script>
    <script src="https://cdn.jsdelivr.net/npm/@fancyapps/ui@5.0/dist/fancybox/fancybox.umd.js"></script>
    <script>Fancybox.bind('[data-fancybox="gallery"]', {});</script>
    <script src="../js/cwinpy.js"></script>
"""

CWINPY_CSS = """body {
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto,
    "Helvetica Neue", Arial, sans-serif;
  padding-top: 4.5rem;
  padding-bottom: 2.5rem;
  color: #212529;
  background-color: #ffffff;
}

.container {
  max-width: 1400px;
}

h1, h2, h3, h4 {
  margin-top: 1.25rem;
  margin-bottom: 0.75rem;
  font-weight: 500;
}

h1 small, h2 small {
  margin-left: 0.4rem;
}

/* Custom observatory navbar colours */
.navbar-custom .navbar-brand,
.navbar-custom .navbar-nav .nav-link {
  color: rgba(255, 255, 255, 0.92);
}

.navbar-custom .navbar-nav .nav-link:hover,
.navbar-custom .navbar-nav .nav-link:focus {
  color: #ffffff;
}

.navbar-custom .navbar-toggler {
  border-color: rgba(255, 255, 255, 0.4);
}

/* Multi-level nested dropdown menus */
.dropdown-submenu {
  position: relative;
}

.dropdown-submenu > .dropdown-menu {
  top: 0;
  left: 100%;
  margin-top: -6px;
  margin-left: -1px;
  max-height: 75vh;
  overflow-y: auto;
}

.dropdown-submenu:hover > .dropdown-menu {
  display: block;
}

.dropdown-submenu > a::after {
  display: inline-block;
  float: right;
  width: 0;
  height: 0;
  margin-top: 0.45em;
  margin-left: 0.5em;
  vertical-align: middle;
  content: "";
  border-top: 0.3em solid transparent;
  border-bottom: 0.3em solid transparent;
  border-left: 0.3em solid;
}

/* Tables */
.table th,
.table td {
  vertical-align: middle;
}

.table thead.sticky-header th {
  position: sticky;
  top: 0;
  z-index: 10;
  background-color: #f8f9fa;
}

a.psr {
  text-decoration: none;
  color: #212529;
}

a.psr:hover {
  text-decoration: none;
  text-shadow: 1px 2px 2px #a1a1a1;
}

/* Images */
img.summary-img {
  max-width: 100%;
  height: auto;
  cursor: pointer;
}

/* Toggle switch */
.switch {
  position: relative;
  display: inline-block;
  width: 42px;
  height: 22px;
  margin-bottom: 0;
}

.switch input {
  opacity: 0;
  width: 0;
  height: 0;
}

.slider {
  position: absolute;
  cursor: pointer;
  top: 0;
  left: 0;
  right: 0;
  bottom: 0;
  background-color: #ccc;
  transition: 0.2s;
}

.slider:before {
  position: absolute;
  content: "";
  height: 16px;
  width: 16px;
  left: 3px;
  bottom: 3px;
  background-color: #ffffff;
  transition: 0.2s;
}

input:checked + .slider {
  background-color: #2196f3;
}

input:checked + .slider:before {
  transform: translateX(20px);
}

.slider.round {
  border-radius: 22px;
}

.slider.round:before {
  border-radius: 50%;
}
"""

CWINPY_JS = """document.addEventListener("DOMContentLoaded", function () {
  // Support click/touch opening of nested dropdown submenus
  var toggles = document.querySelectorAll(".dropdown-submenu > a.dropdown-toggle");
  toggles.forEach(function (el) {
    el.addEventListener("click", function (e) {
      e.preventDefault();
      e.stopPropagation();
      var submenu = el.nextElementSibling;
      if (!submenu) {
        return;
      }
      var siblings = el.closest(".dropdown-menu").querySelectorAll(".dropdown-menu");
      siblings.forEach(function (menu) {
        if (menu !== submenu) {
          menu.classList.remove("show");
        }
      });
      submenu.classList.toggle("show");
    });
  });
});

function myFunction() {
  // Filter visible table rows using the navbar search input
  var input = document.getElementById("search");
  if (!input) {
    return;
  }
  var filter = input.value.toUpperCase();
  var rows = document.querySelectorAll("table tbody tr");
  rows.forEach(function (row) {
    var text = row.textContent || row.innerText;
    row.style.display = text.toUpperCase().indexOf(filter) > -1 ? "" : "none";
  });
}

function show_expert_div() {
  // Toggle visibility of optional expert-only blocks
  var blocks = document.querySelectorAll(".expert-div");
  blocks.forEach(function (el) {
    el.style.display = el.style.display === "none" ? "block" : "none";
  });
}
"""


class CWPage:
    """
    Class for generating CWInPy HTML summary pages using Bootstrap styling.
    """

    def __init__(self, html_file, web_dir, base_url, label):
        if hasattr(html_file, "close") and hasattr(html_file, "name"):
            self.html_file = html_file.name
            html_file.close()
        elif isinstance(html_file, (str, os.PathLike)):
            self.html_file = str(html_file)
        else:
            raise TypeError("html_file must be a file path or file pointer.")

        self.web_dir = web_dir
        self.base_url = base_url
        self.label = label
        self.content = []

    @staticmethod
    def _check_content(content) -> str:
        text = str(content)
        return text if text.endswith("\n") else text + "\n"

    def add_content(self, content, indent=0):
        """
        Append HTML line(s) to the page buffer for writing when closed.
        """

        pad = " " * indent
        if isinstance(content, list):
            for line in content:
                self.content.append(pad + self._check_content(line))
        else:
            self.content.append(pad + self._check_content(content))

    def make_div(
        self,
        indent: int = 0,
        _class: str = None,
        _style: str = None,
        _id: str = None,
    ):
        """
        Open a ``<div>`` element with optional class, inline style, and id.
        """

        attrs = []
        if _class is not None:
            attrs.append(f"class='{_class}'")
        if _style is not None:
            attrs.append(f"style='{_style}'")
        if _id is not None:
            attrs.append(f"id='{_id}'")
        attr_str = (" " + " ".join(attrs)) if attrs else ""
        self.add_content(f"<div{attr_str}>\n", indent=indent)

    def end_div(self, indent: int = 0):
        """
        Close a ``<div>`` element.
        """

        self.add_content("</div>\n", indent=indent)

    def make_container(self, indent: int = 0, style: str = "max-width:1400px"):
        """
        Open a Bootstrap ``container`` ``<div>``.
        """

        self.make_div(indent=indent, _class="container", _style=style)

    def end_container(self, indent: int = 0):
        """
        Close a Bootstrap ``container`` ``<div>``.
        """

        self.end_div(indent=indent)

    def _setup_navbar(self, background_colour: str = None):
        if background_colour == "navbar-dark" or background_colour is None:
            self.add_content(
                "<nav class='navbar navbar-expand-sm navbar-dark bg-dark fixed-top'>\n"
            )
        else:
            self.add_content(
                "<nav class='navbar navbar-expand-sm navbar-dark fixed-top "
                f"navbar-custom' style='background-color: {background_colour}'>\n"
            )
        self.add_content(
            "<button class='navbar-toggler' type='button' "
            "data-toggle='collapse' data-target='#collapsibleNavbar'>\n",
            indent=2,
        )
        self.add_content("<span class='navbar-toggler-icon'></span>\n", indent=4)
        self.add_content("</button>\n", indent=2)

    def make_navbar(
        self,
        links: dict = None,
        search: bool = False,
        background_color: str = None,
        toggle: bool = False,
    ):
        """
        Create a Bootstrap navigation bar supporting up to two nested dropdown
        levels.

        Parameters
        ----------
        links: dict
            Dictionary of navbar link labels and target URLs (or nested dicts).
        search: bool, optional
            If True, include a table search input box in the navbar.
        background_color: str, optional
            Custom CSS background colour for the navbar.
        toggle: bool, optional
            If True, include an expert-mode toggle switch.
        """

        if links is None:
            raise ValueError("Please specify links for use with navbar")

        self._setup_navbar(background_color)
        self.add_content(
            "<div class='collapse navbar-collapse' id='collapsibleNavbar'>\n", indent=4
        )
        self.add_content("<ul class='navbar-nav mr-auto'>\n", indent=6)

        for idx, (name, link) in enumerate(links.items()):
            if isinstance(link, dict):
                drop_id = f"navdrop-{idx}"
                self.add_content("<li class='nav-item dropdown'>\n", indent=8)
                self.add_content(
                    f"<a class='nav-link dropdown-toggle' href='#' id='{drop_id}' "
                    "role='button' data-toggle='dropdown' aria-haspopup='true' "
                    f"aria-expanded='false'>{name}</a>\n",
                    indent=10,
                )
                self.add_content(
                    f"<ul class='dropdown-menu' aria-labelledby='{drop_id}'>\n",
                    indent=10,
                )

                for sub_idx, (ddn, ddl) in enumerate(link.items()):
                    if isinstance(ddl, dict):
                        sub_id = f"{drop_id}-sub-{sub_idx}"
                        self.add_content("<li class='dropdown-submenu'>\n", indent=12)
                        self.add_content(
                            "<a class='dropdown-item dropdown-toggle' href='#' "
                            f"id='{sub_id}' data-toggle='dropdown' "
                            f"aria-haspopup='true' aria-expanded='false'>{ddn}</a>\n",
                            indent=14,
                        )
                        self.add_content(
                            f"<ul class='dropdown-menu' aria-labelledby='{sub_id}'>\n",
                            indent=14,
                        )
                        for dddn, dddl in ddl.items():
                            self.add_content(
                                f"<li><a class='dropdown-item' href='{dddl}'>"
                                f"{dddn}</a></li>\n",
                                indent=16,
                            )
                        self.add_content("</ul>\n", indent=14)
                        self.add_content("</li>\n", indent=12)
                    else:
                        self.add_content(
                            f"<li><a class='dropdown-item' href='{ddl}'>"
                            f"{ddn}</a></li>\n",
                            indent=12,
                        )

                self.add_content("</ul>\n", indent=10)
                self.add_content("</li>\n", indent=8)
            else:
                self.add_content("<li class='nav-item'>\n", indent=8)
                self.add_content(
                    f"<a class='nav-link' href='{link}'>{name}</a>\n",
                    indent=10,
                )
                self.add_content("</li>\n", indent=8)

        self.add_content("</ul>\n", indent=6)

        if toggle:
            self.add_content(
                "<div style='margin-right: 1em;' data-toggle='tooltip' "
                "title='Activate expert mode'>\n",
                indent=6,
            )
            self.add_content("<label class='switch'>\n", indent=8)
            self.add_content(
                "<input type='checkbox' onchange='show_expert_div()'>\n", indent=10
            )
            self.add_content("<span class='slider round'></span>\n", indent=10)
            self.add_content("</label>\n", indent=8)
            self.add_content("</div>\n", indent=6)

        if search:
            self.add_content("<div class='form-inline my-2 my-lg-0'>\n", indent=6)
            self.add_content(
                "<input class='form-control form-control-sm mr-sm-2' type='text' "
                "placeholder='Search' id='search' onkeyup='myFunction()'>\n",
                indent=8,
            )
            self.add_content(
                "<button class='btn btn-sm btn-outline-light my-2 my-sm-0' "
                "type='button' onclick='myFunction()'>Search</button>\n",
                indent=8,
            )
            self.add_content("</div>\n", indent=6)

        self.add_content("</div>\n", indent=4)
        self.add_content("</nav>\n")

    def make_table(
        self,
        headings: list = None,
        contents: list = None,
        format: str = "table-striped table-sm",
        accordian: bool = False,
        accordion: bool = False,
        accordian_header: str = "Summary Table",
    ):
        """
        Generate a standard Bootstrap table from a list of column ``headings``
        and a 2D list of row ``contents``.
        """

        use_accordion = bool(accordian or accordion)
        acc_id = f"table-collapse-{len(self.content)}"

        if use_accordion:
            self.make_div(_class="accordion", _id=f"acc-{acc_id}", indent=2)
            self.make_div(_class="card", indent=4)
            self.make_div(_class="card-header", indent=6)
            self.add_content(
                f"<button class='btn btn-link' type='button' data-toggle='collapse' "
                f"data-target='#{acc_id}'>{accordian_header}</button>\n",
                indent=8,
            )
            self.end_div(indent=6)
            self.make_div(_id=acc_id, _class="collapse", indent=6)
            self.make_div(_class="card-body", indent=8)

        self.make_div(_class="table-responsive", indent=4)
        self.add_content(f"<table class='table {format}'>\n", indent=6)

        if headings:
            self.add_content("<thead>\n", indent=8)
            self.add_content("<tr>\n", indent=10)
            for heading in headings:
                self.add_content(f"<th>{heading}</th>\n", indent=12)
            self.add_content("</tr>\n", indent=10)
            self.add_content("</thead>\n", indent=8)

        if contents:
            self.add_content("<tbody>\n", indent=8)
            for row in contents:
                self.add_content("<tr>\n", indent=10)
                for cell in row:
                    self.add_content(f"<td>{cell}</td>\n", indent=12)
                self.add_content("</tr>\n", indent=10)
            self.add_content("</tbody>\n", indent=8)

        self.add_content("</table>\n", indent=6)
        self.end_div(indent=4)

        if use_accordion:
            self.end_div(indent=8)
            self.end_div(indent=6)
            self.end_div(indent=4)
            self.end_div(indent=2)

    def make_results_table(
        self,
        contents: dict,
        format: str = "table-striped table-sm",
        sticky_header: bool = True,
        highlight_psrs: dict = None,
    ):
        """
        Generate a multi-column Bootstrap summary table of pulsar results.

        Parameters
        ----------
        contents: dict
            A dictionary keyed by pulsar link/name, with values being dicts
            mapping each result heading to either a formatted value string or
            a sub-dictionary keyed by detector prefix.
        format: str
            Bootstrap table class names. Default is ``"table-striped table-sm"``.
        sticky_header: bool
            Keep the table header sticky when scrolling. Default is True.
        highlight_psrs: dict
            Optional dictionary mapping pulsar keys to tooltip descriptions for
            highlighted rows.
        """

        if not contents:
            return

        h1 = {"&nbsp;": 1}
        l1 = next(iter(contents.values()))
        h1.update({r: len(l1[r]) if isinstance(l1[r], dict) else 1 for r in l1})

        self.make_div(_class="container", _style="max-width:1400px", indent=4)
        wrapper_style = "max-height:75vh; overflow-y:auto;" if sticky_header else None
        self.make_div(_class="table-responsive", _style=wrapper_style, indent=6)
        self.add_content(
            f"<table class='table {format}' style='max-width:1400px'>\n", indent=8
        )

        headertooltips = {
            RESULTS_HEADER_FORMATS[p]["htmlshort"]: RESULTS_HEADER_FORMATS[p]["tooltip"]
            for p in RESULTS_HEADER_FORMATS
        }
        headertooltips.update(
            {
                PULSAR_HEADER_FORMATS[p]["html"]: PULSAR_HEADER_FORMATS[p]["tooltip"]
                for p in PULSAR_HEADER_FORMATS
            }
        )

        thead_cls = " class='sticky-header'" if sticky_header else ""
        self.add_content(f"<thead{thead_cls}>\n", indent=10)

        # first row of header: parameter names
        self.add_content("<tr class='table-light'>\n", indent=12)
        for i, h in enumerate(h1):
            cclass = "" if not i else " class='border-left'"
            if h in headertooltips:
                tip = html.escape(headertooltips[h], quote=True)
                self.add_content(
                    f"<th{cclass} colspan='{h1[h]}' style='text-align:center' "
                    f"data-toggle='tooltip' data-html='true' title='{tip}'>{h}</th>\n",
                    indent=14,
                )
            else:
                self.add_content(
                    f"<th{cclass} colspan='{h1[h]}' style='text-align:center'>"
                    f"{h}</th>\n",
                    indent=14,
                )
        self.add_content("</tr>\n", indent=12)

        # second row of header: detector prefixes
        self.add_content("<tr class='table-light'>\n", indent=12)
        self.add_content("<th>Pulsar</th>\n", indent=14)
        for h in l1:
            if isinstance(l1[h], dict):
                for d in l1[h]:
                    self.add_content(f"<th class='border-left'>{d}</th>\n", indent=14)
            else:
                self.add_content("<th class='border-left'>&nbsp;</th>\n", indent=14)
        self.add_content("</tr>\n", indent=12)
        self.add_content("</thead>\n", indent=10)

        # table body
        self.add_content("<tbody>\n", indent=10)
        for psr, row_dict in contents.items():
            if isinstance(highlight_psrs, dict) and psr in highlight_psrs:
                tip = html.escape(highlight_psrs[psr], quote=True)
                self.add_content(
                    f"<tr class='table-success' data-toggle='tooltip' "
                    f"data-html='true' title='{tip}'>\n",
                    indent=12,
                )
            else:
                self.add_content("<tr>\n", indent=12)

            self.add_content(f"<td style='white-space:nowrap'>{psr}</td>\n", indent=14)

            for value in row_dict.values():
                cells = value.values() if isinstance(value, dict) else (value,)
                for cell in cells:
                    cell_str = str(cell)
                    td_cls = (
                        "table-info" if cell_str.startswith("<b>") else "border-left"
                    )
                    self.add_content(
                        f"<td class='{td_cls}' style='white-space:nowrap'>"
                        f"{cell_str}</td>\n",
                        indent=14,
                    )

            self.add_content("</tr>\n", indent=12)

        self.add_content("</tbody>\n", indent=10)
        self.add_content("</table>\n", indent=8)
        self.end_div(indent=6)
        self.end_div(indent=4)

    def insert_image(
        self,
        path: str,
        justify: str = "center",
        width: int = 850,
        fancybox: bool = True,
    ):
        """
        Insert an image inside a Bootstrap container with optional Fancybox
        lightbox zooming.

        Parameters
        ----------
        path: str
            Relative path to the image file.
        justify: str, optional
            Horizontal alignment: ``"center"`` (default), ``"left"``, or ``"right"``.
        width: int, optional
            Display width in pixels. Default is 850.
        fancybox: bool, optional
            Wrap image in a Fancybox gallery link. Default is True.
        """

        self.make_container()
        img_id = Path(path).stem

        styles = [f"width:{width}px", "max-width:100%", "cursor:pointer"]
        classes = ["summary-img"]
        if justify == "center":
            classes.extend(["mx-auto", "d-block"])
        elif justify == "left":
            styles.append("float:left")
        elif justify == "right":
            styles.append("float:right")

        style_attr = "; ".join(styles)
        class_attr = " ".join(classes)
        img_tag = (
            f"<img src='{path}' id='{img_id}' alt='No image available' "
            f"style='{style_attr}' class='{class_attr}'>"
        )
        if fancybox:
            line = f"<a href='{path}' data-fancybox='gallery'>{img_tag}</a>\n"
        else:
            line = f"{img_tag}\n"

        self.add_content(line, indent=2)
        self.end_container()

    def make_heading(
        self,
        htext: str,
        hsubtext: str = None,
        hsize: Union[str, int] = "1",
        anchor: str = None,
    ):
        """
        Insert an ``<hN>`` heading element inside a Bootstrap container.

        Parameters
        ----------
        htext: str
            The text of the heading.
        hsubtext: str, optional
            Optional small muted text after the main heading text.
        hsize: str, int, optional
            Heading level (default ``"1"`` for ``<h1>``).
        anchor: str, optional
            Optional HTML ``id`` anchor for linking.
        """

        self.make_container()
        subtext = (
            "" if hsubtext is None else f" <small class='text-muted'>{hsubtext}</small>"
        )
        if anchor is None:
            anchortext = "".join(
                c for c in htext.lower().replace(" ", "-") if c.isalnum() or c == "-"
            )
        else:
            anchortext = anchor

        self.add_content(f"<h{hsize} id='{anchortext}'>{htext}{subtext}</h{hsize}>\n")
        self.end_container()

    def close(self):
        """
        Finalise the HTML document and append buffered content to disk.
        """

        self.add_content(
            "<script>$('[data-toggle=\"tooltip\"]').tooltip({ html: true });</script>\n"
        )
        self.add_content("</body>\n</html>\n")

        with open(self.html_file, "a", encoding="utf-8") as fp:
            fp.writelines(self.content)


def make_html(
    web_dir: Union[str, Path],
    label: str,
    suffix: str = None,
    title: str = "Summary Pages",
) -> Path:
    """
    Create the initial HTML page header in ``<web_dir>/html/``.

    Parameters
    ----------
    web_dir: str, Path
        Base output directory for the summary website.
    label: str
        Base label used to construct the HTML filename.
    suffix: str, optional
        Optional suffix appended to ``label``.
    title: str, optional
        HTML ``<title>`` text. Default is ``"Summary Pages"``.

    Returns
    -------
    htmlfile: Path
        Path to the created HTML file.
    """

    pagename = f"{label}.html" if suffix is None else f"{label}_{suffix}.html"
    htmldir = Path(web_dir) / "html"
    htmldir.mkdir(parents=True, exist_ok=True)
    htmlfile = htmldir / pagename

    header = (
        "<!DOCTYPE html>\n"
        "<html lang='en'>\n"
        "<head>\n"
        "    <meta charset='utf-8'>\n"
        "    <meta name='viewport' content='width=device-width, initial-scale=1'>\n"
        f"    <title>{title}</title>\n"
        f"{SCRIPTS_AND_CSS}"
        "</head>\n"
        "<body>\n"
    )
    htmlfile.write_text(header, encoding="utf-8")
    return htmlfile


def open_html(
    web_dir: Union[str, Path],
    base_url: str,
    html_page: Union[str, Path],
    label: str,
) -> CWPage:
    """
    Open an HTML page inside ``web_dir`` for adding content via :class:`CWPage`.

    Parameters
    ----------
    web_dir: str, Path
        Directory containing the HTML file.
    base_url: str
        URL corresponding to the HTML file.
    html_page: str, Path
        Page name or path to the HTML file.
    label: str
        Identifier label for the page.
    """

    web_path = Path(web_dir)
    web_path.mkdir(parents=True, exist_ok=True)

    page_name = Path(html_page).name
    if not page_name.endswith(".html"):
        page_name = f"{page_name}.html"

    htmlfile = web_path / page_name
    htmlfile.touch(exist_ok=True)
    return CWPage(htmlfile, web_path, base_url, label)


def copy_css_and_js_scripts(webdir: Union[str, Path]):
    """
    Write CWInPy CSS and JavaScript assets into ``<webdir>/css`` and ``<webdir>/js``.

    Parameters
    ----------
    webdir: str, Path
        Base output directory for the summary website.
    """

    base = Path(webdir)
    css_dir = base / "css"
    js_dir = base / "js"
    css_dir.mkdir(parents=True, exist_ok=True)
    js_dir.mkdir(parents=True, exist_ok=True)

    (css_dir / "cwinpy.css").write_text(CWINPY_CSS, encoding="utf-8")
    (js_dir / "cwinpy.js").write_text(CWINPY_JS, encoding="utf-8")
