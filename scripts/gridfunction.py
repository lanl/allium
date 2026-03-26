#!/usr/bin/env python3
import numpy as np 
import json 

class GridFunction:
	def __init__(self, base, ts, var):
		path = f'{base}_{ts:06d}'
		with open(f'{path}.mfem_root', 'r') as inp:
			db = json.load(inp)

		main = db['dsets']['main']
		procs = main['domains']
		time = main['time']
		time_step = main['time_step']

		x_global = []
		val_global = []
		for proc in range(procs):
			x = []
			val = []
			pid = f'{proc:06d}'
			mesh_f = open(f'{path}/mesh.{pid}', 'r')

			connectivity = []
			vertices = []

			for line in mesh_f:
				if (line.startswith('dimension')):
					dim = int(next(mesh_f))
				elif (line.startswith('elements')):
					Ne = int(next(mesh_f))
					for e in range(Ne):
						data = next(mesh_f).split(' ')
						assert(len(data)==4)
						attr = int(data[0])
						elem_type = int(data[1])
						assert(elem_type == 1)
						v1 = int(data[2])
						v2 = int(data[3])
						connectivity.append([v1,v2])
				elif (line.startswith('vertices')):
					Nvert = int(next(mesh_f))
					vdim = int(next(mesh_f))
					for v in range(Nvert):
						vertices.append(float(next(mesh_f)))

			mesh_f.close()

			T_f = open(f'{path}/{var}.{pid}', 'r')
			line = next(T_f)
			line = next(T_f)
			fes = line.split(': ')[1].strip()
			p = int(fes[-1])
			line = next(T_f)
			vdim = int(line.split(': ')[1])
			line = next(T_f)
			ordering = int(line.split(': ')[1])
			line = next(T_f)

			data = []
			for line in T_f:
				data.append(float(line))

			T_f.close()

			for e in range(Ne):
				vids = connectivity[e]
				v = [vertices[i] for i in vids]
				if (p==0):
					local = [data[e], data[e]]
				else:
					local = [data[i] for i in [2*e, 2*e+1]]
				x += v
				val += local 

			# loc_order = np.argsort(x)
			# x_global.append(np.array(x)[loc_order])
			# val_global.append(np.array(val)[loc_order])
			elmap = np.argsort([x[2*e] for e in range(Ne)])
			xs = []
			vs = []
			for e in elmap:
				xs.append(x[2*e])
				vs.append(val[2*e])
				vs.append(val[2*e+1])
			xs.append(x[2*elmap[-1]+1])
			x_global.append(xs)
			val_global.append(vs)

		X = []
		Y = [] 
		start = [np.min(x) for x in x_global]
		order = np.argsort(start)

		for idx in order:
			xlocal = x_global[idx]
			val_local = val_global[idx]
			for x in xlocal:
				X.append(x)
			for y in val_local:
				Y.append(y)

		self.x = np.array(X)
		self.v = np.unique(self.x)
		self.y = np.array(Y)
		assert(len(self.y) == 2*(len(self.v)-1))

	def Interpolate(self, e, xi):
		assert(xi>=0 and xi<=1.0)
		data = self.y[[2*e,2*e+1]]
		basis = [1.0-xi, xi]
		return data@basis 

	def Evaluate(self, x):
		idx = np.searchsorted(self.v, x)
		if (idx == len(self.v)-1):
			idx -= 1
		if (x < self.v[idx]):
			idx -= 1 
		assert(x >= self.v[idx] and x <= self.v[idx+1])
		h = self.v[idx+1] - self.v[idx]
		xi = (x - self.v[idx])/(self.v[idx+1] - self.v[idx])
		assert(xi >= 0 and xi <= 1.0)
		interp = (1-xi)*self.v[idx] + xi*self.v[idx+1]
		if (np.fabs(interp - x) > 1e-13):
			print(f'{x = :f}, {interp = :f}, {h = :f}')
			raise RuntimeError(f'bad interpolation')
		return self.Interpolate(idx, xi)

	def Error(self, ref, qorder=1):
		ip, w = np.polynomial.legendre.leggauss(qorder)
		ip = 0.5*ip + 0.5
		w *= 0.5	
		err = 0.0
		mag = 0.0
		for e in range(len(self.v)-1):
			for i in range(len(ip)):
				my = self.Interpolate(e, ip[i])
				ex = ref.Evaluate(np.dot([1-ip[i], ip[i]],[self.v[e], self.v[e+1]]))
				err += (my - ex)**2 * w[i] * (self.v[e+1] - self.v[e])
				mag += ex**2 * w[i] * (self.v[e+1] - self.v[e])

		return np.sqrt(err) / np.sqrt(mag)

	def ErrorLinf(self, ref, qorder=1):
		ips, ws = np.polynomial.legendre.leggauss(qorder)
		ips = 0.5*ips + 0.5
		ws *= 0.5	
		err = 0.0
		mag = 0.0

		for e in range(len(self.v)-1):
			for ip,w in zip(ips, ws):
				my = self.Interpolate(e, ip)
				ex = ref.Evaluate(np.dot([1-ip, ip], [self.v[e], self.v[e+1]]))
				err = max(err, np.fabs(ex - my))
				mag = max(mag, ex)

		return err / mag 

	def Plot(self, p=1):
		ip = np.linspace(0,1,p+1)

		Ne = len(self.v)-1
		x = np.zeros((p+1)*Ne)
		y = np.zeros((p+1)*Ne)
		idx = 0
		for e in range(len(self.v)-1):
			v = self.v[[e,e+1]]
			for xi in ip:
				x[idx] = (1.0 - xi)*v[0] + xi*v[1]
				y[idx] = self.Interpolate(e, xi)
				idx += 1 

		return x, y

	def PlotError(self, ref, p=1):
		ip, w = np.polynomial.legendre.leggauss(p+1)
		ip = 0.5*ip + 0.5 
		w *= 0.5 

		Ne = len(self.v) - 1
		x = np.zeros(len(ip)*Ne)
		y = np.zeros(len(ip)*Ne)
		idx = 0
		mag = 0.0
		for e in range(Ne):
			v = self.v[[e,e+1]]
			for xi in ip:
				x[idx] = (1.0 - xi)*v[0] + xi*v[1]
				ex = ref.Evaluate(x[idx])
				y[idx] = np.fabs(self.Interpolate(e, xi) - ex)
				mag = max(mag, ex)
				idx += 1 

		return x,y/mag

if __name__ == '__main__':
	import argparse 
	parser = argparse.ArgumentParser()
	parser.add_argument('bases', help='list of files to plot', nargs='+')
	parser.add_argument('-s', '--ts', help='time step id', type=int, default=1)
	parser.add_argument('-v', '--var', help='variable name', type=str, required=True)
	parser.add_argument('-r', '--reference', help='reference dataset to plot', type=str, required=True)
	parser.add_argument('-q', '--qorder', help='plotting Legendre quadrature order', type=int, default=3)
	args = parser.parse_args()

	ref = GridFunction(args.reference, args.ts, args.var)
	for i,base in enumerate(args.bases):
		gf = GridFunction(base, args.ts, args.var)
		err = gf.Error(ref, args.qorder)
		print(f'{base}: {err:.3e}')