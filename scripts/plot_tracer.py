#!/usr/bin/env python3

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import argparse 

def Load(file, key):
	df = pd.read_csv(file)
	return np.array(df['time'])/args.time_conversion, np.array(df[key])

parser = argparse.ArgumentParser()
parser.add_argument('bases', help='list of files to plot', nargs='+')
parser.add_argument('-s', '--ts', help='time step id', type=int, default=1)
parser.add_argument('-v', '--var', help='variable name', type=str, required=True)
parser.add_argument('-l', '--labels', help='legend entries', type=str, nargs='+', default=[])
parser.add_argument('-o', '--output', help='file name to save', type=str, default=None)
parser.add_argument('-x', '--x-axis', help='label for x axis', type=str, default=None)
parser.add_argument('-y', '--y-axis', help='label for y axis', type=str, default=None)
parser.add_argument('-ylim', '--ylim', help='ylim', nargs=2, type=float, default=[])
parser.add_argument('-tc', '--time-conversion', help='scale time', type=float, default=1.0)
parser.add_argument('-i', '--inset', help='inset x range', nargs=2, type=float, default=[])
parser.add_argument('-lt', '--line-type', help='list of line types', type=int, nargs='+', default=[])
parser.add_argument('-c', '--colors', help='list of colors', type=int, nargs='+', default=[])
parser.add_argument('-lfs', '--legend-font-size', help='font size for legend entries', type=int, default=None)
# parser.add_argument('-c', '--component', help='component to select for vector-valued lineout', type=int, default=None)
# parser.add_argument('-t', '--title', help='plot title', type=str, default=None)
# parser.add_argument('-lfs', '--label-font-size', help='font size for axis labels', default=18, type=int)
# parser.add_argument('-legfs', '--legend-font-size', help='font size for legend entries', default=18, type=int)
args = parser.parse_args()

color_cycler = plt.rcParams['axes.prop_cycle']
colors = color_cycler.by_key()['color']

if (len(args.line_type)):
	lt = ['-' if l==0 else '--' for l in args.line_type]
else:
	lt = ['-' for base in args.bases]

if (len(args.colors)==0):
	cid = [i for i in range(len(args.bases))]
else:
	cid = args.colors

fig,ax = plt.subplots()
for i,base in enumerate(args.bases):
	t,v = Load(base, args.var)
	if (args.labels):
		plt.semilogx(t,v, lt[i], label=args.labels[i], color=colors[cid[i]])
	else:
		plt.semilogx(t,v, lt[i], color=colors[cid[i]])
if (args.labels):
	if (args.legend_font_size):
		plt.legend(fontsize=args.legend_font_size)
	else:
		plt.legend()
if (args.x_axis):
	plt.xlabel(args.x_axis)
if (args.y_axis):
	plt.ylabel(args.y_axis)
if (args.ylim):
	plt.ylim(args.ylim[0], args.ylim[1])

if (len(args.inset)>0):
	axin = ax.inset_axes([.1, .15, .45, .45])
	axin.patch.set_alpha(0)

	ymin = np.inf 
	ymax = 0.0
	for i,base in enumerate(args.bases):
		t,v = Load(base, args.var)

		idx = np.argwhere((t>= args.inset[0]) & (t<=args.inset[1]))
		y2 = v[idx[:,0]]
		ymin = min(ymin, np.min(y2))
		ymax = max(ymax, np.max(y2))

		axin.semilogx(t,v, lt[i], color=colors[cid[i]])
	axin.set_xlim(args.inset[0], args.inset[1])
	axin.set_ylim(ymin*0.95, ymax/0.95)
	axin.spines['top'].set_visible(True)
	axin.spines['right'].set_visible(True)
	ax.indicate_inset_zoom(axin)

if (args.output):
	plt.savefig(args.output)
else:
	plt.show()