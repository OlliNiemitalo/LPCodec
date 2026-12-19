#!/usr/bin/env python3
"""Render pedagogical signal-flow and 2D-cascade diagrams into docs/images/ using Tectonic + pdftoppm."""

from __future__ import annotations

import pathlib
import shutil
import subprocess

REPO = pathlib.Path(__file__).resolve().parent.parent
OUT_DIR = REPO / "docs" / "images"
SCRATCH = REPO / "tmp" / "checks" / "exposition_diagrams"

SIGNAL_FLOW_TEX = r"""\documentclass[tikz,border=10pt]{standalone}
\usepackage{amsmath,mathtools}
\usepackage{unicode-math}
\usetikzlibrary{arrows.meta,positioning,calc,backgrounds}

\definecolor{lpink}{HTML}{18324A}
\definecolor{lpblue}{HTML}{1F5AA6}
\definecolor{lpteal}{HTML}{0B7A6B}
\definecolor{lpamber}{HTML}{B35900}
\definecolor{lpgray}{HTML}{52606D}
\definecolor{lpcard}{HTML}{F7FAFC}
\definecolor{lpbox}{HTML}{FFFFFF}
\definecolor{lpdith}{HTML}{FBF5EC}

\tikzset{
  >=Stealth,
  flowarrow/.style={-{Stealth[length=5.5pt,width=4.2pt]}, line width=0.85pt, draw=lpink},
  ditharrow/.style={-{Stealth[length=5pt,width=4pt]}, line width=0.8pt, draw=lpamber, densely dashed},
  blk/.style={draw=lpink, line width=0.75pt, rounded corners=3pt, fill=lpbox, inner sep=5pt, align=center, font=\footnotesize\sffamily, text=lpink},
  predblk/.style={draw=lpblue, line width=0.8pt, rounded corners=3pt, fill=lpblue!7, inner sep=5pt, align=center, font=\footnotesize\sffamily, text=lpink},
  dithblk/.style={draw=lpamber, line width=0.85pt, rounded corners=3pt, fill=lpdith, inner sep=5pt, align=center, font=\footnotesize\sffamily, text=lpink},
  codeblk/.style={draw=lpteal, line width=0.8pt, rounded corners=3pt, fill=lpteal!8, inner sep=5pt, align=center, font=\footnotesize\sffamily, text=lpink},
  sumj/.style={circle, draw=lpink, line width=0.85pt, fill=lpbox, minimum size=16pt, inner sep=0pt, font=\footnotesize\bfseries, text=lpink},
  dotj/.style={circle, fill=lpink, inner sep=1.3pt},
  lbl/.style={font=\scriptsize\sffamily, text=lpgray, align=center},
  sig/.style={font=\footnotesize, text=lpink},
  panelhdr/.style={font=\small\sffamily\bfseries, text=lpink, anchor=west}
}

\begin{document}
\begin{tikzpicture}[background rectangle/.style={fill=white}, show background rectangle]

% =========================================================================
% PANEL (A): 1D LOSSLESS PREDICTION & RECONSTRUCTION SIGNAL FLOW
% =========================================================================
\node[panelhdr] at (0, 6.85) {(a) 1D Lossless Integer Prediction and Exact Mirror Reconstruction ($W$-bit wrapping arithmetic $\oplus_W, \ominus_W$)};

\fill[lpcard, rounded corners=5pt, draw=lpink!22, line width=0.6pt] (0, 2.85) rectangle (9.80, 6.45);
\fill[lpcard, rounded corners=5pt, draw=lpink!22, line width=0.6pt] (11.40, 2.85) rectangle (21.20, 6.45);

\node[font=\footnotesize\sffamily\bfseries, text=lpblue, anchor=west] at (0.28, 6.12) {ENCODER};
\node[font=\footnotesize\sffamily\bfseries, text=lpteal, anchor=west] at (11.68, 6.12) {DECODER (100\% integer-only, zero drift)};

% Encoder nodes
\node[sig] (xin) at (0.58, 5.25) {$x[t]$};
\node[blk] (diff1) at (2.50, 5.25) {1st Difference\\[-1pt]\scriptsize $d[t] = x[t] \ominus_W x[t{-}1]$};
\node[sumj] (esum) at (5.45, 5.25) {$\ominus_W$};
\node[codeblk] (ecoder) at (8.30, 5.25) {Variable-Length\\[-1pt]Bit Coder ($k$)};
\node[predblk] (epred) at (6.35, 3.60) {2-Step Integer Predictor ($\div 16$ fixed-point)\\[-1pt]\scriptsize $\hat{d}[t] = \lfloor (c_1 d[t{-}1] + c_2 d[t{-}2] + 8) / 16 \rfloor$};

\coordinate (etap) at (4.42, 5.25);
\node[dotj] at (etap) {};
\draw[flowarrow] (xin) -- (diff1.west);
\draw[flowarrow] (diff1.east) -- node[above, sig, pos=0.40] {$d[t]$} (esum.west);
\draw[flowarrow] (esum.east) -- node[above, sig] {$r[t]$} node[below, lbl] {small\\errors} (ecoder.west);
\draw[flowarrow] (etap) -- ++(0, -0.78) -| ([xshift=-7pt]epred.west) -- (epred.west);
\draw[flowarrow] (epred.north -| esum) -- node[right, sig, pos=0.52] {$\hat{d}[t]$} (esum.south);
\node[lbl] at (1.65, 3.60) {Anchor $a = x[0]$\\[-1pt]stored once};

% Bitstream bridge
\node[codeblk] (dcoder) at (12.70, 5.25) {Bit\\[-1pt]Decoder};
\draw[flowarrow, line width=1.05pt, draw=lpteal] (ecoder.east) -- node[above, font=\scriptsize\sffamily\bfseries, text=lpteal] {Compressed Bytes} node[below, lbl] {$a, c_1, c_2, k$\\$+ \text{bits}(r)$} (dcoder.west);

% Decoder nodes
\node[sumj] (dsum) at (14.90, 5.25) {$\oplus_W$};
\node[blk] (csum) at (18.35, 5.25) {Cumulative Sum\\[-1pt]\scriptsize $x[t] = x[t{-}1] \oplus_W d[t]$};
\node[sig] (xout) at (20.60, 5.25) {$x[t]$};
\node[predblk] (dpred) at (14.90, 3.60) {Identical Integer Predictor ($\div 16$ fixed-point)\\[-1pt]\scriptsize $\hat{d}[t] = \lfloor (c_1 d[t{-}1] + c_2 d[t{-}2] + 8) / 16 \rfloor$};

\coordinate (dtap) at (16.15, 5.25);
\node[dotj] at (dtap) {};
\draw[flowarrow] (dcoder.east) -- node[above, sig] {$r[t]$} (dsum.west);
\draw[flowarrow] (dsum.east) -- node[above, sig, pos=0.38] {$d[t]$} (csum.west);
\draw[flowarrow] (csum.east) -- (xout);
\draw[flowarrow] (dtap) -- ++(0, -0.78) -| ([xshift=7pt]dpred.east) -- (dpred.east);
\draw[flowarrow] (dpred.north) -- node[left, sig, pos=0.52] {$\hat{d}[t]$} (dsum.south);

% =========================================================================
% PANEL (B): CLOSED-LOOP SUBTRACTIVELY DITHERED LOSSY SIGNAL FLOW
% =========================================================================
\node[panelhdr] at (0, 2.20) {(b) Closed-Loop Subtractively Dithered Lossy Mode (Step $\Delta = 2 e_{\max}$: strict $|\hat{x}[i]-x[i]| \le \Delta/2$, unbiased white error)};

\fill[lpcard, rounded corners=5pt, draw=lpink!22, line width=0.6pt] (0, -3.15) rectangle (9.80, 1.80);
\fill[lpcard, rounded corners=5pt, draw=lpink!22, line width=0.6pt] (11.40, -3.15) rectangle (21.20, 1.80);

\node[font=\footnotesize\sffamily\bfseries, text=lpblue, anchor=west] at (0.28, 1.48) {ENCODER};
\node[font=\footnotesize\sffamily\bfseries, text=lpteal, anchor=west] at (11.68, 1.48) {DECODER};

% Shared PRNG banner above both pipelines
\node[dithblk] (prng) at (10.60, 1.18) {Shared Counter-Based Generator (\texttt{Threefry-4x32-12})\\[-1pt]\scriptsize keyed by $(\text{chunk\_key},\, \text{global index } i) \;\Longrightarrow\; u[i] \in [-\Delta/2, +\Delta/2)$};

% Encoder lossy forward path
\node[sig] (lx) at (0.72, -0.05) {$x[i]$};
\node[blk] (quant) at (2.68, -0.05) {Dithered Round\\[-1pt]\scriptsize $q[i] = \mathrm{round}\!\big(\frac{x[i]+u[i]}{\Delta}\big)$};
\node[sumj] (lqsum) at (5.75, -0.05) {$-$};
\node[codeblk] (lecoder) at (8.30, -0.05) {Conditioned\\[-1pt]Bit Coder};

% Encoder clean history + dither-conditioned predictor
\node[blk] (erecon) at (2.68, -1.78) {Subtract Dither\\[-1pt]\scriptsize $\hat{x}[i] = q[i]\Delta - u[i]$};
\node[predblk] (lepred) at (6.60, -1.78) {Dither-Aware Guess\\[-1pt]\scriptsize $\hat{y}[i] = P(\hat{x}[{<}i])$\\[-1pt]\scriptsize $\hat{q}[i] = \mathrm{round}\!\big(\frac{\hat{y}[i]+u[i]}{\Delta}\big)$};

\coordinate (lqtap) at (4.65, -0.05);
\node[dotj] at (lqtap) {};
\draw[flowarrow] (lx) -- (quant.west);
\draw[flowarrow] (quant.east) -- node[above, sig, pos=0.42] {$q[i]$} (lqsum.west);
\draw[flowarrow] (lqsum.east) -- node[above, sig] {$r[i]$} (lecoder.west);
\draw[flowarrow] (lqtap) -- ++(0, -0.95) -| (erecon.north);
\draw[flowarrow] (erecon.east) -- node[above, lbl] {clean\\$\hat{x}[{<}i]$} (lepred.west);
\draw[flowarrow] (lepred.north -| lqsum) -- node[left, sig, pos=0.50] {$\hat{q}[i]$} (lqsum.south);

% Decoder lossy path
\node[codeblk] (ldcoder) at (12.65, -0.05) {Bit\\[-1pt]Decoder};
\node[sumj] (ldsum) at (14.70, -0.05) {$+$};
\node[blk] (drecon) at (17.65, -0.05) {Subtract Dither\\[-1pt]\scriptsize $\hat{x}[i] = q[i]\Delta - u[i]$};
\node[sig] (lxout) at (20.20, -0.05) {$\hat{x}[i]$};
\node[predblk] (ldpred) at (15.55, -1.78) {Identical Dither-Aware Guess\\[-1pt]\scriptsize $\hat{y}[i] = P(\hat{x}[{<}i])$\\[-1pt]\scriptsize $\hat{q}[i] = \mathrm{round}\!\big(\frac{\hat{y}[i]+u[i]}{\Delta}\big)$};

\coordinate (ldtap) at (19.42, -0.05);
\node[dotj] at (ldtap) {};
\draw[flowarrow, line width=1.05pt, draw=lpteal] (lecoder.east) -- node[above, font=\scriptsize\sffamily\bfseries, text=lpteal] {Compressed Bytes} node[below, lbl] {$\text{chunk\_key}$\\$+ \text{bits}(r)$} (ldcoder.west);
\draw[flowarrow] (ldcoder.east) -- node[above, sig] {$r[i]$} (ldsum.west);
\draw[flowarrow] (ldsum.east) -- node[above, sig, pos=0.45] {$q[i]$} (drecon.west);
\draw[flowarrow] (drecon.east) -- (lxout);
\draw[flowarrow] (ldtap) |- (ldpred.east);
\draw[flowarrow] (ldpred.north -| ldsum) -- node[left, sig, pos=0.50] {$\hat{q}[i]$} (ldsum.south);

% Zero-crossing perimeter routing for shared dither u[i]
\draw[ditharrow] (prng.west) -| node[pos=0.80, right, font=\scriptsize, text=lpamber] {$+u[i]$} (quant.north);
\draw[ditharrow] (2.68, 1.18) -- (0.24, 1.18) -- (0.24, -2.85) -| node[pos=0.82, right, font=\scriptsize, text=lpamber] {$-u[i]$} (erecon.south);
\draw[ditharrow] (2.68, -2.85) -| node[pos=0.82, right, font=\scriptsize, text=lpamber] {$+u[i]$} (lepred.south);

\draw[ditharrow] (prng.east) -| node[pos=0.80, left, font=\scriptsize, text=lpamber] {$-u[i]$} (drecon.north);
\draw[ditharrow] (17.65, 1.18) -- (20.92, 1.18) -- (20.92, -2.85) -| node[pos=0.82, right, font=\scriptsize, text=lpamber] {$+u[i]$} (ldpred.south);

\node[lbl] at (10.60, -3.52) {Subtracting known $u[{<}i]$ before predicting cancels artificial dither flips in $r[i]$ while leaving reconstructed $\hat{x}[i]$ completely unchanged.};

\end{tikzpicture}
\end{document}
"""

CASCADE_2D_TEX = r"""\documentclass[tikz,border=10pt]{standalone}
\usepackage{amsmath,mathtools}
\usepackage{unicode-math}
\usetikzlibrary{arrows.meta,positioning,calc,backgrounds}

\definecolor{lpink}{HTML}{18324A}
\definecolor{lpblue}{HTML}{1F5AA6}
\definecolor{lpteal}{HTML}{0B7A6B}
\definecolor{lpamber}{HTML}{C26200}
\definecolor{lpgray}{HTML}{52606D}
\definecolor{lpcard}{HTML}{F7FAFC}

\tikzset{
  >=Stealth,
  flowarrow/.style={-{Stealth[length=5.5pt,width=4.2pt]}, line width=0.9pt, draw=lpink},
  lbl/.style={font=\scriptsize\sffamily, text=lpgray, align=center},
  panelhdr/.style={font=\small\sffamily\bfseries, text=lpink, anchor=west}
}

\begin{document}
\begin{tikzpicture}[background rectangle/.style={fill=white}, show background rectangle]

% =========================================================================
% PANEL (A): 2D CASCADE ON A 4x4 TILE
% =========================================================================
\node[panelhdr] at (0, 5.55) {(a) Two-Pass Prediction on a $4\times 4$ Tile (Differences Taken at Most Once)};
\fill[lpcard, rounded corners=5pt, draw=lpink!22, line width=0.6pt] (0, 0.0) rectangle (12.15, 5.15);

% Stage 1: Raw 4x4 grid X[y, x]
\node[font=\footnotesize\sffamily\bfseries, text=lpink] at (1.75, 4.65) {1. Raw $4\times 4$ Tile $X[y,x]$};
\foreach \r in {0,1,2,3} {
  \foreach \c in {0,1,2,3} {
    \pgfmathsetmacro{\xx}{0.65 + \c*0.56}
    \pgfmathsetmacro{\yy}{3.72 - \r*0.56}
    \fill[lpblue!10, draw=lpink!60, line width=0.5pt] (\xx,\yy) rectangle ++(0.56,0.56);
    \node[font=\tiny, text=lpink] at (\xx+0.28, \yy+0.28) {$X_{\r,\c}$};
  }
}
\draw[-{Stealth[length=4pt]}, lpgray] (0.65, 1.84) -- node[below, font=\scriptsize\sffamily] {axis $x$ (Pass 0)} (2.89, 1.84);
\draw[-{Stealth[length=4pt]}, lpgray] (0.45, 4.28) -- node[left, font=\scriptsize\sffamily, rotate=90, anchor=south] {axis $y$} (0.45, 2.04);

% Arrow Pass 0
\draw[flowarrow] (3.08, 3.16) -- node[above, font=\scriptsize\sffamily\bfseries, text=lpblue] {Pass 0} node[below, lbl] {1st diff +\\row predict} (4.22, 3.16);

% Stage 2: Anchor column A[y] + Row residuals R^(0)[y, 1..3]
\node[font=\footnotesize\sffamily\bfseries, text=lpink] at (5.72, 4.65) {2. After Pass 0 (Rows)};
\foreach \r in {0,1,2,3} {
  \pgfmathsetmacro{\yy}{3.72 - \r*0.56}
  \fill[lpamber!24, draw=lpamber!90!black, line width=0.6pt] (4.42,\yy) rectangle ++(0.56,0.56);
  \node[font=\tiny\bfseries, text=lpink] at (4.70, \yy+0.28) {$A_{\r}$};
  \foreach \c in {1,2,3} {
    \pgfmathsetmacro{\xx}{4.58 + \c*0.56}
    \fill[lpblue!20, draw=lpblue!80!black, line width=0.5pt] (\xx,\yy) rectangle ++(0.56,0.56);
    \node[font=\tiny, text=lpink] at (\xx+0.28, \yy+0.28) {$R^{(0)}_{\r,\c}$};
  }
}
\node[lbl, text=lpamber!90!black] at (4.65, 1.56) {anchor\\levels};
\node[lbl, text=lpblue!90!black] at (6.02, 1.56) {zero-centered\\row errors};

% Arrow Pass 1
\draw[flowarrow] (7.02, 3.16) -- node[above, font=\scriptsize\sffamily\bfseries, text=lpteal] {Pass 1} node[below, lbl] {along\\columns $y$} (8.16, 3.16);

% Stage 3: Final coded symbols
\node[font=\footnotesize\sffamily\bfseries, text=lpink] at (9.85, 4.65) {3. Final Coded Tile};
\fill[lpink!85, draw=lpink, line width=0.6pt] (8.36, 3.72) rectangle ++(0.56,0.56);
\node[font=\tiny\bfseries, text=white] at (8.64, 4.00) {$X_{0,0}$};
\foreach \r in {1,2,3} {
  \pgfmathsetmacro{\yy}{3.72 - \r*0.56}
  \fill[lpamber!42, draw=lpamber!90!black, line width=0.6pt] (8.36,\yy) rectangle ++(0.56,0.56);
  \node[font=\tiny, text=lpink] at (8.64, \yy+0.28) {$r^A_{\r}$};
}
\foreach \r in {0,1,2,3} {
  \foreach \c in {1,2,3} {
    \pgfmathsetmacro{\xx}{8.52 + \c*0.56}
    \pgfmathsetmacro{\yy}{3.72 - \r*0.56}
    \fill[lpteal!22, draw=lpteal!85!black, line width=0.5pt] (\xx,\yy) rectangle ++(0.56,0.56);
    \node[font=\tiny, text=lpink] at (\xx+0.28, \yy+0.28) {$R^{(1)}_{\r,\c}$};
  }
}
\node[lbl, align=left, anchor=west] at (0.35, 0.58) {%
  $\bullet$ \textbf{Corner $X_{0,0}$:} 1 unpredicted value per tile. \quad
  $\bullet$ \textbf{Anchor edge $r^A_{1..3}$:} 1st difference + prediction along $y$.\\
  $\bullet$ \textbf{Interior $R^{(1)}_{y, 1..3}$:} Predicted along $y$ \emph{without} a 2nd difference (avoids doubling sensor noise variance).};

% =========================================================================
% PANEL (B): CHUNK DIRECTORY & SUB-CHUNK PARTIAL READS
% =========================================================================
\node[panelhdr] at (12.65, 5.55) {(b) Sub-Chunk Directory \& Partial Byte-Range Reads};
\fill[lpcard, rounded corners=5pt, draw=lpink!22, line width=0.6pt] (12.65, 0.0) rectangle (20.45, 5.15);

\node[font=\scriptsize\sffamily\bfseries, text=lpink, anchor=west] at (12.90, 4.70) {Compressed Chunk Byte Stream};
\fill[lpink!15, draw=lpink, line width=0.6pt] (12.90, 3.92) rectangle (14.28, 4.48);
\node[font=\tiny\sffamily, align=center, text=lpink] at (13.59, 4.20) {Header +\\[-1pt]\texttt{chunk\_key}};
\fill[lpamber!22, draw=lpamber!90!black, line width=0.6pt] (14.28, 3.92) rectangle (15.66, 4.48);
\node[font=\tiny\sffamily, align=center, text=lpink] at (14.97, 4.20) {Lengths\\[-1pt]$\ell_0 \dots \ell_8$};

\fill[white, draw=lpink!55] (15.66, 3.92) rectangle (16.12, 4.48); \node[font=\tiny, text=lpgray] at (15.89,4.20) {$T_0$};
\fill[white, draw=lpink!55] (16.12, 3.92) rectangle (16.58, 4.48); \node[font=\tiny, text=lpgray] at (16.35,4.20) {$T_1$};
\fill[white, draw=lpink!55] (16.58, 3.92) rectangle (17.04, 4.48); \node[font=\tiny, text=lpgray] at (16.81,4.20) {$T_2$};
\fill[white, draw=lpink!55] (17.04, 3.92) rectangle (17.50, 4.48); \node[font=\tiny, text=lpgray] at (17.27,4.20) {$T_3$};
\fill[lpteal!28, draw=lpteal!90!black, line width=0.8pt] (17.50, 3.92) rectangle (18.08, 4.48); \node[font=\tiny\bfseries, text=lpink] at (17.79,4.20) {$T_4$};
\fill[lpteal!28, draw=lpteal!90!black, line width=0.8pt] (18.08, 3.92) rectangle (18.66, 4.48); \node[font=\tiny\bfseries, text=lpink] at (18.37,4.20) {$T_5$};
\fill[white, draw=lpink!55] (18.66, 3.92) rectangle (19.12, 4.48); \node[font=\tiny, text=lpgray] at (18.89,4.20) {$T_6$};
\fill[white, draw=lpink!55] (19.12, 3.92) rectangle (19.58, 4.48); \node[font=\tiny, text=lpgray] at (19.35,4.20) {$T_7$};
\fill[white, draw=lpink!55] (19.58, 3.92) rectangle (20.04, 4.48); \node[font=\tiny, text=lpgray] at (19.81,4.20) {$T_8$};

% 3x3 subchunk grid below
\node[font=\scriptsize\sffamily\bfseries, text=lpink, anchor=west] at (12.90, 3.30) {3$\times$3 Sub-Chunk Grid};
\foreach \tr in {0,1,2} {
  \foreach \tc in {0,1,2} {
    \pgfmathtruncatemacro{\tid}{\tr*3 + \tc}
    \pgfmathsetmacro{\gx}{13.00 + \tc*0.82}
    \pgfmathsetmacro{\gy}{2.28 - \tr*0.72}
    \ifnum\tid=4
      \fill[lpteal!24, draw=lpteal!90!black, line width=0.75pt] (\gx,\gy) rectangle ++(0.82,0.72);
    \else\ifnum\tid=5
      \fill[lpteal!24, draw=lpteal!90!black, line width=0.75pt] (\gx,\gy) rectangle ++(0.82,0.72);
    \else
      \fill[white, draw=lpink!50, line width=0.5pt] (\gx,\gy) rectangle ++(0.82,0.72);
    \fi\fi
    \node[font=\scriptsize\sffamily, text=lpink] at (\gx+0.41, \gy+0.36) {$T_{\tid}$};
  }
}
% Query window dashed box overlapping T4 and T5
\draw[lpamber, line width=1.15pt, densely dashed, rounded corners=1.5pt] (14.08, 1.70) rectangle (15.26, 2.15);
\node[font=\scriptsize\sffamily\bfseries, text=lpamber, anchor=west] at (15.75, 2.42) {Query window};
\node[lbl, align=left, anchor=west] at (15.75, 1.58) {Fetches \& decodes\\only \textbf{$T_4, T_5$} via\\HTTP \texttt{Range} read\\(skips 7 of 9 tiles)};
\draw[-{Stealth[length=4.5pt]}, lpteal!85!black, line width=0.85pt] (18.08, 3.88) to[out=-120,in=45] (15.48, 2.30);

\node[lbl, align=left, anchor=west] at (12.90, 0.48) {Global \texttt{chunk\_key} index keeps tile\\borders 100\% seam-free in lossy mode.};

\end{tikzpicture}
\end{document}
"""


def render_one(name: str, tex_src: str) -> pathlib.Path:
    SCRATCH.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tex_path = SCRATCH / f"{name}.tex"
    pdf_path = SCRATCH / f"{name}.pdf"
    png_prefix = SCRATCH / name
    tex_path.write_text(tex_src, encoding="utf-8")

    tectonic = REPO / "tmp" / "bin" / "tectonic"
    if not tectonic.exists():
        subprocess.run([str(REPO / "scripts" / "build-paper")], cwd=REPO, check=True)

    subprocess.run(
        [str(tectonic), "-X", "compile", str(tex_path), "--outdir", str(SCRATCH)],
        cwd=REPO,
        check=True,
    )
    subprocess.run(
        ["pdftoppm", "-png", "-r", "220", "-singlefile", str(pdf_path), str(png_prefix)],
        cwd=REPO,
        check=True,
    )
    out_png = OUT_DIR / f"{name}.png"
    shutil.copy2(SCRATCH / f"{name}.png", out_png)
    out_pdf = REPO / "paper" / f"fig_{name.removeprefix('lpcodec_')}.pdf"
    shutil.copy2(pdf_path, out_pdf)
    print(
        f"Rendered {out_png.relative_to(REPO)} ({out_png.stat().st_size:,} B) "
        f"& {out_pdf.relative_to(REPO)} ({out_pdf.stat().st_size:,} B)"
    )
    return out_png


def main() -> None:
    render_one("lpcodec_signal_flow", SIGNAL_FLOW_TEX)
    render_one("lpcodec_2d_cascade", CASCADE_2D_TEX)


if __name__ == "__main__":
    main()
