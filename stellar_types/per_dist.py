import sys
import numpy as np
import matplotlib.pyplot as plt
from astropy.io import fits
from scipy.interpolate import RectBivariateSpline
from scipy.optimize import curve_fit

data_name = sys.argv[1]
comp_name = sys.argv[2]
rvm = float(sys.argv[3])
outprefix = sys.argv[4]

print(rvm)

x = np.linspace(np.log10(1), np.log10(500), num=1000)
y = np.linspace(np.log10(0.4), np.log10(22), num=1000)

#per = np.logspace(np.log10(1.), np.log10(400), num=9)[:-1]
#print(per)
per = np.logspace(np.log10(0.78125), np.log10(400), num=10)[:-1]

def kde_anywhere(Z, pmin, pmax, rmin, rmax):
	pmask = (np.where((x >= np.log10(pmin)) & (x <= np.log10(pmax)))[0][0], 
			np.where((x >= np.log10(pmin)) & (x <= np.log10(pmax)))[0][-1])
	rmask = (np.where((y >= np.log10(rmin)) & (y <= np.log10(rmax)))[0][0], 
			np.where((y >= np.log10(rmin)) & (y <= np.log10(rmax)))[0][-1])

	return(Z[pmask[0]:pmask[1]+1, rmask[0]:rmask[1]+1])

def bin_data(kde, comp, mp, mr):
	kde_smol = np.zeros((len(mp)-1, len(mr)-1))

	for i in range(len(mp)-1):
		for j in range(len(mr)-1):
			z = kde_anywhere(kde/comp, mp[i], mp[i+1], mr[j], mr[j+1])
			kde_smol[i, j] = np.sum(z)*(np.diff(x)[0]*np.diff(y)[0])

	return(kde_smol)

def per_dist(x, C, beta, P0, gamma):
    return(C * x**beta * (1 - np.exp(-(x/P0)**gamma)) *0.25)

def fit_dist(kde, comp, rvm):
	per_c = 0.5*(per[1:] + per[:-1])
	rad = np.array([1.0, rvm, 4.0])
	occ = bin_data(kde, comp, per, rad)

	popt_se, pcov_se = curve_fit(per_dist, per_c, occ[:,0], p0=[10**-0.32, -0.3, 6.5, 2.7])
	popt_sn, pcov_sn = curve_fit(per_dist, per_c, occ[:,1], p0=[10**-0.28, -0.1, 11.9, 2.4])

	#print(popt_se)

	# plt.step(per, np.append(occ[:,0], 0), where='post', color="k", alpha = 0.1)
	# plt.plot(per, per_dist(per, *popt_se), color='gold', alpha=0.1, linestyle='--')
	# plt.step(per, np.append(occ[:,1], 0), where='post', color="k", alpha = 0.1)
	# plt.plot(per, per_dist(per, *popt_sn), color='springgreen', alpha=0.1, linestyle='--')
	return(popt_se, popt_sn)

def load_comp(fname):
	hdulist = fits.open(fname)
	cumulative_array = hdulist[0].data
	kiclist = np.asarray(hdulist[1].data, dtype=np.int32)
	probtot = np.transpose(cumulative_array[1])
	prihdr = hdulist[0].header
	min_comp_period = prihdr["MINPER"]
	max_comp_period = prihdr["MAXPER"]
	n_comp_period = prihdr["NPER"]
	min_comp_rp = prihdr["MINRP"]
	max_comp_rp = prihdr["MAXRP"]
	n_comp_rp = prihdr["NRP"]

	period_want = np.linspace(min_comp_period, max_comp_period, n_comp_period)
	rp_want = np.linspace(min_comp_rp, max_comp_rp, n_comp_rp)
	period_want2d, rp_want2d = np.meshgrid(period_want, rp_want)

	numCompVeInterp = RectBivariateSpline(period_want, rp_want, probtot)
	return numCompVeInterp(10**x, 10**y), kiclist.size

if __name__ == "__main__":
	data = np.load(data_name, mmap_mode='r')
	print(data_name, data.shape)
	comp, nstars = load_comp(comp_name)
	print(comp_name)

	sn = np.zeros((data.shape[0], 4))
	se = np.zeros((data.shape[0], 4))

	# plt.figure()
	for n in range(data.shape[0]):
		
		try:
			se[n], sn[n] = fit_dist(data[n], comp, rvm)
		except:
			print("I fucked up")
			pass
	# plt.xscale('log')
	# plt.xlabel(r'Period (days)', fontsize=18)
	# plt.ylabel('Number of Planets Per Star', fontsize=18)
	# plt.yscale('log')
	# plt.ylim(1e-6, 0.25)
	# #plt.xlim(1, 400)
	# plt.show()

	print(np.median(se[:, 1]), np.median(sn[:, 1]))
	print(np.median(se[:, 2]), np.median(sn[:, 2]))
	np.savetxt(outprefix+"_per_sn.csv", sn, delimiter=',')
	np.savetxt(outprefix+"_per_se.csv", se, delimiter=',')