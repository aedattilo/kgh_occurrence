import sys
import numpy as np
import matplotlib.pyplot as plt
from astropy.io import fits
from scipy.interpolate import RectBivariateSpline
from scipy.optimize import curve_fit

data_name = sys.argv[1]
comp_name = sys.argv[2]
p0 = float(sys.argv[3])
p1 = float(sys.argv[4])
outprefix = sys.argv[5]

print(p0, p1)

x = np.linspace(np.log10(1), np.log10(500), num=1000)
y = np.linspace(np.log10(0.4), np.log10(22), num=1000)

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

def gauss(x, a, mu, sigma):
	return a*np.exp(-((x-mu)/sigma) **2 )

def line(x, m, b):
	return(m*x + b)

def find_valley(kde, comp):
	'''
	Returns the location of the peak of the sub-Neptunes and the super-Earths.

			Parameters:
					occ (numpy array): radius marginalized occurrence
					v (float): index of the radius valley in mr
					mr (array): radius array

			Returns:
					whatever idk

	'''
	rad = np.logspace(np.log10(1.4), np.log10(2.2), num=50)
	per = np.array([p0, p1])

	occ = bin_data(kde, comp, per, rad)

	return(rad[np.argmin(occ)])

def find_peaks(kde, comp, m):
	'''
	Returns the location of the peak of the sub-Neptunes and the super-Earths.

			Parameters:
					occ (numpy array): radius marginalized occurrence
					v (float): index of the radius valley in mr
					mr (array): radius array

			Returns:
					whatever idk

	'''
	if p1 < 100.:
		rad = np.logspace(np.log10(0.742997149), np.log10(4.), num=18)
	else:
		rad = np.logspace(np.log10(1), np.log10(4.), num=15)

	rad_c = 0.5*(rad[1:] + rad[:-1])
	per = np.array([p0, p1])
	occ = bin_data(kde, comp, per, rad)

	v = np.where(rad > m)[0][0]
	print(rad[v])

	popt_sn, pcov_sn = curve_fit(gauss, rad_c[v:], occ[0,:][v:])
	popt_se, pcov_se = curve_fit(gauss, rad_c[:v+1], occ[0,:v+1][:v+1])
	popt_se_l, pcov_se_l = curve_fit(line, rad_c[:v+1], occ[0,:v+1][:v+1])

	aic_gauss = 2*popt_se.shape[0] - 2*log_likelihood_gauss(popt_se, rad, 
							np.append(occ[0,:], 0), 0.25*np.append(occ[0,:], 0))

	aic_lin = 2*popt_se_l.shape[0] - 2*log_likelihood_lin(popt_se_l, rad, 
							np.append(occ[0,:], 0), 0.25*np.append(occ[0,:], 0))

	plt.step(rad, np.append(occ[0,:], 0), where='post', color="#8F0000")
	plt.plot(rad[v:], gauss(rad[v:], *popt_sn))
	plt.plot(rad[:v], gauss(rad[:v], *popt_se))
	plt.plot(rad[:v], line(rad[:v], *popt_se_l))

	return popt_sn, popt_se, popt_se_l, aic_gauss, aic_lin

def calc_ratio(kde, comp, m):
	if p1 < 100.:
		rad = np.logspace(np.log10(0.742997149), np.log10(4.), num=18)
	else:
		rad = np.logspace(np.log10(1), np.log10(4.), num=15)

	per = np.array([p0, p1])
	occ = bin_data(kde, comp, per, rad)

	v = np.where(rad > m)[0][0]
	F_se_f = np.trapz(np.append(occ[0, :], 0)[:v+1], rad[:v+1])
	F_sn_f = np.trapz(np.append(occ[0, :], 0)[v:], rad[v:])
	return(F_sn_f/F_se_f)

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

def log_likelihood_gauss(theta, x, y, yerr):
	a, mu, sigma = theta
	model = gauss(x, a, mu, sigma)
	sigma2 = yerr**2 + model**2 * np.exp(2)
	return -0.5 * np.sum((y - model) ** 2 / sigma2 + np.log(sigma2))

def log_likelihood_lin(theta, x, y, yerr):
	m, b = theta
	model = line(x, m, b)
	sigma2 = yerr**2 + model**2 * np.exp(2)
	return -0.5 * np.sum((y - model) ** 2 / sigma2 + np.log(sigma2))

if __name__ == "__main__":
	data = np.load(data_name, mmap_mode='r')
	print(data_name, data.shape)
	comp, nstars = load_comp(comp_name)
	print(comp_name)

	mins = np.zeros(100,)
	F = np.zeros(100,)
	sn = np.zeros((100, 3))
	se = np.zeros((100, 3))
	se_l = np.zeros((100, 2))
	aic_g = np.zeros(100,)
	aic_l = np.zeros(100,)

	plt.figure()
	for n in range(100):
		mins[n] = find_valley(data[n], comp)
		F[n] = calc_ratio(data[n], comp, mins[n])
		try:
			sn[n], se[n], se_l[n], aic_g[n], aic_l[n] = find_peaks(data[n], comp, mins[n])
		except:
			print("I fucked up")
			pass

	plt.show()
	#print(np.nanmedian(mins), np.nanmedian(sn[:, 1]), np.nanmedian(se[:, 1]), np.nanmedian(F), np.min(aic_g), np.min(aic_l))
	#np.savetxt(outprefix+"_min.csv", mins, delimiter=',')
	#np.savetxt(outprefix+"_ratio.csv", F, delimiter=',')
	#np.savetxt(outprefix+"_sn.csv", sn, delimiter=',')
	#np.savetxt(outprefix+"_se.csv", se, delimiter=',')
	#np.savetxt(outprefix+"_se_l.csv", se_l, delimiter=',')
