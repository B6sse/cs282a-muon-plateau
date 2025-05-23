import matplotlib

matplotlib.rcParams["lines.linewidth"] = 1
matplotlib.rcParams["font.family"] = "sans-serif"
matplotlib.rcParams["legend.fontsize"] = 6
matplotlib.rcParams["axes.labelsize"] = 6
matplotlib.rcParams["xtick.labelsize"] = 6
matplotlib.rcParams["ytick.labelsize"] = 6
matplotlib.rcParams["legend.title_fontsize"] = 6
matplotlib.rcParams["axes.spines.top"] = False
matplotlib.rcParams["axes.spines.right"] = False
matplotlib.rcParams["figure.dpi"] = 250
matplotlib.rcParams["figure.figsize"] = (2, 1.35)
matplotlib.rcParams["mathtext.fontset"] = "stixsans"
matplotlib.rcParams["xtick.major.size"] = 2
matplotlib.rcParams["xtick.major.width"] = 0.5
matplotlib.rcParams["ytick.major.size"] = 2
matplotlib.rcParams["ytick.major.width"] = 0.5
matplotlib.rcParams["axes.linewidth"] = 0.5
matplotlib.rcParams["xtick.minor.visible"] = True
matplotlib.rcParams["ytick.minor.visible"] = True
matplotlib.rcParams["xtick.minor.width"] = 0.2
matplotlib.rcParams["ytick.minor.width"] = 0.2
matplotlib.rcParams["xtick.minor.size"] = 1
matplotlib.rcParams["ytick.minor.size"] = 1



colors = [
    "#004d40",
    "#009688",
    "#80cbc4",
    "#e0f2f1",
]  # Dark Teal -> Teal -> Light Cyan -> Very Light Cyan/White

# Create the colormap objects
cmap = matplotlib.colors.LinearSegmentedColormap.from_list("custom_teal_cyan_white", colors)