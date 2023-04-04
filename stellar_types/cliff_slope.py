import sys
import numpy as np
import matplotlib.pyplot as plt
from astropy.io import fits
from scipy.interpolate import RectBivariateSpline
from scipy.optimize import curve_fit
from matplotlib.ticker import FuncFormatter
from scipy.stats import ks_2samp, anderson_ksamp, ttest_ind


fn = sys.argv[1]

x = np.linspace(np.log10(1), np.log10(500), num=1000)
y = np.linspace(np.log10(0.4), np.log10(22), num=1000)
xg, yg = np.meshgrid(x, y, indexing='ij')

mp = np.array([30., 100, 300, 500])
mr = np.logspace(np.log10(2.5), np.log10(6), num=5)

mpc = 0.5*(mp[1:]+mp[:-1])
mrc = 0.5*(mr[1:]+mr[:-1])

mpg, mrg = np.meshgrid(mp[:-1], mr[:-1], indexing='ij')

def kde_anywhere(Z, pmin, pmax, rmin, rmax):
	#x = np.linspace(np.log10(pmin), np.log10(pmax), num=1000)
	#y = np.linspace(np.log10(rmin), np.log10(rmax), num=1000)
	#xg, yg = np.meshgrid(x, y, indexing='ij')
	pmask = (np.where((x >= np.log10(pmin)) & (x <= np.log10(pmax)))[0][0], 
			np.where((x >= np.log10(pmin)) & (x <= np.log10(pmax)))[0][-1])
	rmask = (np.where((y >= np.log10(rmin)) & (y <= np.log10(rmax)))[0][0], 
			np.where((y >= np.log10(rmin)) & (y <= np.log10(rmax)))[0][-1])

	return(Z[pmask[0]:pmask[1]+1, rmask[0]:rmask[1]+1])
#			xg[pmask[0]:pmask[1]+1, rmask[0]:rmask[1]+1], 
#			yg[pmask[0]:pmask[1]+1, rmask[0]:rmask[1]+1]) 

def bin_data(kde, comp, mp, mr):
	kde_smol = np.zeros((len(mp)-1, len(mr)-1))
	#kde_smol_err = np.zeros((len(mp)-1, len(mr)-1))

	for i in range(len(mp)-1):
		for j in range(len(mr)-1):
			z = kde_anywhere(kde/comp, mp[i], mp[i+1], mr[j], mr[j+1])
			kde_smol[i, j] = np.sum(z)*(np.diff(x)[0]*np.diff(y)[0])

	return(kde_smol)

def slope(x, m, b):
    return m*x + b

def find_slope(data, comp):
	slopes = np.zeros((data.shape[0], 3, 2))

	for i in range(data.shape[0]):
		print("**********")
		# compute the occurrence along the axis
		occ = bin_data(data[i], comp, mp, mr)
		print(occ)

		ax1.step(mrc, occ[0, :len(mr)], color="#DA6B51", where='post', alpha=0.5)
		ax1.step(mrc, occ[1, :len(mr)], color="#7C5874", where='post', alpha=0.5)
		ax1.step(mrc, occ[2, :len(mr)], color="#332F54", where='post', alpha=0.5)
		#print(occ.shape)

		popt_0, cov_0 = curve_fit(slope, mrc, occ[0, :])
		popt_1, cov_1 = curve_fit(slope, mrc, occ[1, :])
		popt_2, cov_2 = curve_fit(slope, mrc, occ[2, :])
		#print(popt_0[0], popt_1[0], popt_2[0])

		ax1.plot(mr, slope(mr, *popt_0), color="#DA6B51", alpha=0.5)
		ax1.plot(mr, slope(mr, *popt_1), color="#7C5874", alpha=0.5)
		ax1.plot(mr, slope(mr, *popt_2), color="#332F54", alpha=0.5)

		ax2.plot(0, popt_0[0], color="#DA6B51", marker='.', alpha=0.5)
		ax2.plot(1, popt_1[0], color="#7C5874", marker='.', alpha=0.5)
		ax2.plot(2, popt_2[0], color="#332F54", marker='.', alpha=0.5)

		slopes[i, 0, :] = [popt_0[0], np.diag(cov_0)[0]]
		slopes[i, 1, :] = [popt_1[0], np.diag(cov_1)[0]]
		slopes[i, 2, :] = [popt_2[0], np.diag(cov_2)[0]]

	return slopes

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

occ = np.zeros((len(mp)-1, len(mr)-1))
rbins = np.logspace(np.log10(1e-5), np.log10(1), num=50)
print(rbins)

f_data = np.load("/Volumes/emma/KDE/ruwe_2022/out0827_F_sboot_1000_01.npy", mmap_mode='r')
print(f_data.shape)
f_comp, f_nstars = load_comp("/Volumes/emma/KDE/ruwe_2022/out0819_F_slog_insol__.fits.gz")

fig1, ax1 = plt.subplots()
fig2, ax2 = plt.subplots()
f_slopes = find_slope(f_data, f_comp)
print(f_slopes[0])

fig = plt.figure()
ax = fig.add_subplot(111)
plt.hist(-f_slopes[:, 0, 0], color="#843456", bins=rbins, alpha=0.6, label=r"$P=10-100$ days", edgecolor='k')
plt.hist(-f_slopes[:, 1, 0], color="#C24D47", bins=rbins, alpha=0.6, label=r"$P=100-300$ days", edgecolor='k')
plt.hist(-f_slopes[:, 2, 0], color="#DD8440", bins=rbins, alpha=0.6, label=r"$P=300-500$ days", edgecolor='k')

plt.axvline(x=-np.mean(f_slopes[:, 0, 0]), color="#843456", linestyle="-.")
plt.axvline(x=-np.mean(f_slopes[:, 1, 0]), color="#C24D47", linestyle="--")
plt.axvline(x=-np.mean(f_slopes[:, 2, 0]), color="#DD8440", linestyle=":")

plt.legend(loc=1)
plt.xlabel("Cliff Slope", fontsize=14)
plt.xscale('log')
plt.gca().invert_xaxis()
plt.xticks([1e-2, 1e-3, 1e-4])
ax.xaxis.set_major_formatter(FuncFormatter(lambda x,pos: '$-\\mathdefault{10^{'+f'{int(np.log10(x))}'+'}}$'))
plt.title("F")
plt.tight_layout()
#plt.savefig("figures/"+fn+"_f_slopes.pdf", dpi=300)

print(np.mean(f_slopes[:, 0, 0]), np.std(f_slopes[:, 0, 0]))
print(np.mean(f_slopes[:, 1, 0]), np.std(f_slopes[:, 1, 0]))
print(np.mean(f_slopes[:, 2, 0]), np.std(f_slopes[:, 2, 0]))

g_data = np.load("/Volumes/emma/KDE/ruwe_2022/out0827_G_sboot_1000_01.npy", mmap_mode='r')
print(g_data.shape)
g_comp, g_nstars = load_comp("/Volumes/emma/KDE/ruwe_2022/out0819_G_slog_insol__.fits.gz")

fig1, ax1 = plt.subplots()
fig2, ax2 = plt.subplots()
g_slopes = find_slope(g_data, g_comp)
print(g_slopes[0])

fig = plt.figure()
ax = fig.add_subplot(111)
plt.hist(-g_slopes[:, 0, 0], color="#843456", bins=rbins, alpha=0.6, label=r"$P=10-100$ days", edgecolor='gray')
plt.hist(-g_slopes[:, 1, 0], color="#C24D47", bins=rbins, alpha=0.6, label=r"$P=100-300$ days", edgecolor='gray')
plt.hist(-g_slopes[:, 2, 0], color="#DD8440", bins=rbins, alpha=0.6, label=r"$P=300-500$ days", edgecolor='gray')

plt.axvline(x=-np.mean(g_slopes[:, 0, 0]), color="#843456", linestyle="-.")
plt.axvline(x=-np.mean(g_slopes[:, 1, 0]), color="#C24D47", linestyle="--")
plt.axvline(x=-np.mean(g_slopes[:, 2, 0]), color="#DD8440", linestyle=":")

plt.legend(loc=1)
plt.xlabel("Cliff Slope", fontsize=14)
plt.xscale('log')
plt.gca().invert_xaxis()
plt.xticks([1e-2, 1e-3, 1e-4])
ax.xaxis.set_major_formatter(FuncFormatter(lambda x,pos: '$-\\mathdefault{10^{'+f'{int(np.log10(x))}'+'}}$'))
plt.title("G")
plt.tight_layout()
#plt.savefig("figures/"+fn+"_g_slopes.pdf", dpi=300)

print(np.mean(g_slopes[:, 0, 0]), np.std(g_slopes[:, 0, 0]))
print(np.mean(g_slopes[:, 1, 0]), np.std(g_slopes[:, 1, 0]))
print(np.mean(g_slopes[:, 2, 0]), np.std(g_slopes[:, 2, 0]))

k_data = np.load("/Volumes/emma/KDE/ruwe_2022/out0827_K_sboot_1000_01.npy", mmap_mode='r')
print(k_data.shape)
k_comp, k_nstars = load_comp("/Volumes/emma/KDE/ruwe_2022/out0819_K_slog_insol__.fits.gz")

fig1, ax1 = plt.subplots()
fig2, ax2 = plt.subplots()
k_slopes = find_slope(k_data, k_comp)
print(k_slopes[0])

fig = plt.figure()
ax = fig.add_subplot(111)
plt.hist(-k_slopes[:, 0, 0], color="#843456", bins=rbins, alpha=0.6, label=r"$P=10-100$ days", edgecolor='gray')
plt.hist(-k_slopes[:, 1, 0], color="#C24D47", bins=rbins, alpha=0.6, label=r"$P=100-300$ days", edgecolor='gray')
plt.hist(-k_slopes[:, 2, 0], color="#DD8440", bins=rbins, alpha=0.6, label=r"$P=300-500$ days", edgecolor='gray')

plt.axvline(x=-np.mean(k_slopes[:, 0, 0]), color="#843456", linestyle="-.")
plt.axvline(x=-np.mean(k_slopes[:, 1, 0]), color="#C24D47", linestyle="--")
plt.axvline(x=-np.mean(k_slopes[:, 2, 0]), color="#DD8440", linestyle=":")

plt.legend(loc=1)
plt.xlabel("Cliff Slope", fontsize=14)
plt.xscale('log')
plt.gca().invert_xaxis()
plt.xticks([1e-2, 1e-3, 1e-4])
ax.xaxis.set_major_formatter(FuncFormatter(lambda x,pos: '$-\\mathdefault{10^{'+f'{int(np.log10(x))}'+'}}$'))
plt.title("K")
plt.tight_layout()
#plt.savefig("figures/"+fn+"_k_slopes.pdf", dpi=300)

print(np.mean(k_slopes[:, 0, 0]), np.std(k_slopes[:, 0, 0]))
print(np.mean(k_slopes[:, 1, 0]), np.std(k_slopes[:, 1, 0]))
print(np.mean(k_slopes[:, 2, 0]), np.std(k_slopes[:, 2, 0]))

fgk_data = np.load("/Volumes/emma/KDE/ruwe_2022/out0827_FGK_sboot_1000_01.npy", mmap_mode='r')
print(fgk_data.shape)
fgk_comp, fgk_nstars = load_comp("/Volumes/emma/KDE/ruwe_2022/out0819_FGK_slog_insol__.fits.gz")

fig1, ax1 = plt.subplots()
fig2, ax2 = plt.subplots()
fgk_slopes = find_slope(fgk_data, fgk_comp)
print(fgk_slopes[0])

fig = plt.figure()
ax = fig.add_subplot(111)
plt.hist(-fgk_slopes[:, 0, 0], color="#843456", bins=rbins, alpha=0.6, label=r"$P=10-100$ days", edgecolor='gray')
plt.hist(-fgk_slopes[:, 1, 0], color="#C24D47", bins=rbins, alpha=0.6, label=r"$P=100-300$ days", edgecolor='gray')
plt.hist(-fgk_slopes[:, 2, 0], color="#DD8440", bins=rbins, alpha=0.6, label=r"$P=300-500$ days", edgecolor='gray')

plt.axvline(x=-np.mean(fgk_slopes[:, 0, 0]), color="#843456", linestyle="-.")
plt.axvline(x=-np.mean(fgk_slopes[:, 1, 0]), color="#C24D47", linestyle="--")
plt.axvline(x=-np.mean(fgk_slopes[:, 2, 0]), color="#DD8440", linestyle=":")

plt.legend(loc=1)
plt.xlabel("Cliff Slope", fontsize=14)
plt.xscale('log')
plt.gca().invert_xaxis()
plt.xticks([1e-2, 1e-3, 1e-4])
ax.xaxis.set_major_formatter(FuncFormatter(lambda x,pos: '$-\\mathdefault{10^{'+f'{int(np.log10(x))}'+'}}$'))
plt.title("FGK")
plt.tight_layout()
#plt.savefig("figures/"+fn+"_fgk_slopes.pdf", dpi=300)

print(np.mean(fgk_slopes[:, 0, 0]), np.std(fgk_slopes[:, 0, 0]))
print(np.mean(fgk_slopes[:, 1, 0]), np.std(fgk_slopes[:, 1, 0]))
print(np.mean(fgk_slopes[:, 2, 0]), np.std(fgk_slopes[:, 2, 0]))
print(occ)

#np.save("f_02_slopes.npy", f_slopes)
#np.save("g_02_slopes.npy", g_slopes)
#np.save("k_02_slopes.npy", k_slopes)
#np.save("fgk_02_slopes.npy", fgk_slopes)

print("**********")
print("STATS BABYYYYYYY")

print("KS: FGK, low & mid", ks_2samp(fgk_slopes[:, 0, 0], fgk_slopes[:, 1, 0]))
print("KS: FGK, mid & high", ks_2samp(fgk_slopes[:, 1, 0], fgk_slopes[:, 2, 0]))
print("KS: FGK, low & high", ks_2samp(fgk_slopes[:, 0, 0], fgk_slopes[:, 2, 0]))
print("T: FGK, low & mid", ttest_ind(fgk_slopes[:, 0, 0], fgk_slopes[:, 1, 0]))
print("T: FGK, mid & high", ttest_ind(fgk_slopes[:, 1, 0], fgk_slopes[:, 2, 0]))
print("T: FGK, low & high", ttest_ind(fgk_slopes[:, 0, 0], fgk_slopes[:, 2, 0]))

print("KS: F, low & mid", ks_2samp(f_slopes[:, 0, 0], f_slopes[:, 1, 0]))
print("KS: F, mid & high", ks_2samp(f_slopes[:, 1, 0], f_slopes[:, 2, 0]))
print("KS: F, low & high", ks_2samp(f_slopes[:, 0, 0], f_slopes[:, 2, 0]))
print("T: F, low & mid", ttest_ind(f_slopes[:, 0, 0], f_slopes[:, 1, 0]))
print("T: F, mid & high", ttest_ind(f_slopes[:, 1, 0], f_slopes[:, 2, 0]))
print("T: F, low & high", ttest_ind(f_slopes[:, 0, 0], f_slopes[:, 2, 0]))

print("KS: G, low & mid", ks_2samp(g_slopes[:, 0, 0], g_slopes[:, 1, 0]))
print("KS: G, mid & high", ks_2samp(g_slopes[:, 1, 0], g_slopes[:, 2, 0]))
print("KS: G, low & high", ks_2samp(g_slopes[:, 0, 0], g_slopes[:, 2, 0]))
print("T: G, low & mid", ttest_ind(g_slopes[:, 0, 0], g_slopes[:, 1, 0]))
print("T: G, mid & high", ttest_ind(g_slopes[:, 1, 0], g_slopes[:, 2, 0]))
print("T: G, low & high", ttest_ind(g_slopes[:, 0, 0], g_slopes[:, 2, 0]))

print("KS: K, low & mid", ks_2samp(k_slopes[:, 0, 0], k_slopes[:, 1, 0]))
print("KS: K, mid & high", ks_2samp(k_slopes[:, 1, 0], k_slopes[:, 2, 0]))
print("KS: K, low & high", ks_2samp(k_slopes[:, 0, 0], k_slopes[:, 2, 0]))
print("T: K, low & mid", ttest_ind(k_slopes[:, 0, 0], k_slopes[:, 1, 0]))
print("T: K, mid & high", ttest_ind(k_slopes[:, 1, 0], k_slopes[:, 2, 0]))
print("T: K, low & high", ttest_ind(k_slopes[:, 0, 0], k_slopes[:, 2, 0]))




print("**********")
fig, (ax1, ax2, ax3) = plt.subplots(nrows=3, ncols=1, sharex=True, figsize=(4.5, 7))
ax1.hist(-f_slopes[:, 0, 0], color="#DD8440", bins=rbins, alpha=0.75, label=r"$P=10-100$ days", edgecolor='gray')
ax1.hist(-f_slopes[:, 1, 0], color="#C24D47", bins=rbins, alpha=0.75, label=r"$P=100-300$ days", edgecolor='gray')
ax1.hist(-f_slopes[:, 2, 0], color="#843456", bins=rbins, alpha=0.75, label=r"$P=300-500$ days", edgecolor='gray')

#ax1.axvline(x=-np.mean(f_slopes[:, 0, 0]), color="#843456", linestyle="-.")
#ax1.axvline(x=-np.mean(f_slopes[:, 1, 0]), color="#C24D47", linestyle="--")
#ax1.axvline(x=-np.mean(f_slopes[:, 2, 0]), color="#DD8440", linestyle=":")

ax1.legend(loc=1)
ax1.annotate("F", xy=(0.9, 0.4), xycoords='axes fraction')
ax1.set_yticks([])

ax2.hist(-g_slopes[:, 0, 0], color="#DD8440", bins=rbins, alpha=0.75, label=r"$P=10-100$ days", edgecolor='gray')
ax2.hist(-g_slopes[:, 1, 0], color="#C24D47", bins=rbins, alpha=0.75, label=r"$P=100-300$ days", edgecolor='gray')
ax2.hist(-g_slopes[:, 2, 0], color="#843456", bins=rbins, alpha=0.75, label=r"$P=300-500$ days", edgecolor='gray')

#ax2.axvline(x=-np.mean(g_slopes[:, 0, 0]), color="#843456", linestyle="-.")
#ax2.axvline(x=-np.mean(g_slopes[:, 1, 0]), color="#C24D47", linestyle="--")
#ax2.axvline(x=-np.mean(g_slopes[:, 2, 0]), color="#DD8440", linestyle=":")
ax2.annotate("G", xy=(0.9, 0.8), xycoords='axes fraction')
ax2.set_yticks([])

ax3.hist(-k_slopes[:, 0, 0], color="#DD8440", bins=rbins, alpha=0.75, label=r"$P=10-100$ days", edgecolor='gray')
ax3.hist(-k_slopes[:, 1, 0], color="#C24D47", bins=rbins, alpha=0.75, label=r"$P=100-300$ days", edgecolor='gray')
ax3.hist(-k_slopes[:, 2, 0], color="#843456", bins=rbins, alpha=0.75, label=r"$P=300-500$ days", edgecolor='gray')

#ax3.axvline(x=-np.mean(k_slopes[:, 0, 0]), color="#843456", linestyle="-.")
#ax3.axvline(x=-np.mean(k_slopes[:, 1, 0]), color="#C24D47", linestyle="--")
#ax3.axvline(x=-np.mean(k_slopes[:, 2, 0]), color="#DD8440", linestyle=":")
ax3.annotate("K", xy=(0.9, 0.8), xycoords='axes fraction')
ax3.set_yticks([])

ax3.set_xlabel("Cliff Slope", fontsize=12)
ax3.set_xscale('log')

ax3.invert_xaxis()
ax3.set_xticks([8e-2, 1e-2, 8e-4])
ax3.xaxis.set_major_formatter(FuncFormatter(lambda x,pos: "-"+f'{x}'))
plt.tight_layout()
#plt.savefig("figures/"+fn+"_types.pdf", dpi=300)

fig = plt.figure()
ax = fig.add_subplot(111)
#plt.hist(-fgk_slopes[:, 0, 0], color="#255628", bins=rbins, alpha=0.6, label="FGK", edgecolor='k')
plt.hist(-f_slopes[:, 0, 0], color="#EBC333", bins=rbins, alpha=0.6, label="F", edgecolor='gray')
plt.hist(-g_slopes[:, 0, 0], color="#005D8F", bins=rbins, alpha=0.6, label="G", edgecolor='gray')
plt.hist(-k_slopes[:, 0, 0], color="#660055", bins=rbins, alpha=0.6, label="K", edgecolor='gray')

plt.xlabel("Cliff Slope", fontsize=14)
plt.legend(loc=1)
plt.xscale('log')
plt.title("Short")
ax.text(1e-3, 50, "P=10-100 days")

plt.gca().invert_xaxis()
plt.xticks([1e-2, 1e-3, 1e-4])
ax.xaxis.set_major_formatter(FuncFormatter(lambda x,pos: '$-\\mathdefault{10^{'+f'{int(np.log10(x))}'+'}}$'))
plt.tight_layout()
#plt.savefig("figures/"+fn+"_short_slopes.pdf", dpi=300)

fig = plt.figure()
ax = fig.add_subplot(111)
#plt.hist(-fgk_slopes[:, 1, 0], color="#255628", bins=rbins, alpha=0.6, label="FGK")
plt.hist(-f_slopes[:, 1, 0], color="#EBC333", bins=rbins, alpha=0.6, label="F", edgecolor='gray')
plt.hist(-g_slopes[:, 1, 0], color="#005D8F", bins=rbins, alpha=0.6, label="G", edgecolor='gray')
plt.hist(-k_slopes[:, 1, 0], color="#660055", bins=rbins, alpha=0.6, label="K", edgecolor='gray')

plt.xlabel("Cliff Slope", fontsize=14)
plt.legend(loc=1)
plt.xscale('log')
plt.title("Mid")
ax.text(1e-3, 18, "P=100-300 days")

plt.gca().invert_xaxis()
plt.xticks([1e-2, 1e-3, 1e-4])
ax.xaxis.set_major_formatter(FuncFormatter(lambda x,pos: '$-\\mathdefault{10^{'+f'{int(np.log10(x))}'+'}}$'))
plt.tight_layout()
#plt.savefig("figures/"+fn+"_mid_slopes.pdf", dpi=300)

fig = plt.figure()
ax = fig.add_subplot(111)
#plt.hist(-fgk_slopes[:, 2, 0], color="#255628", bins=rbins, alpha=0.6, label="FGK")
plt.hist(-f_slopes[:, 2, 0], color="#EBC333", bins=rbins, alpha=0.6, label="F", edgecolor='gray')
plt.hist(-g_slopes[:, 2, 0], color="#005D8F", bins=rbins, alpha=0.6, label="G", edgecolor='gray')
plt.hist(-k_slopes[:, 2, 0], color="#660055", bins=rbins, alpha=0.6, label="K", edgecolor='gray')

plt.xlabel("Cliff Slope", fontsize=14)
plt.legend(loc=1)
plt.xscale('log')
plt.title("Long")
ax.text(1e-3, 15, "P=300-500 days")
#plt.xticks(rbins, labels=-rbins)
plt.gca().invert_xaxis()
ax3.set_xticks([8e-2, 1e-2, 8e-4])
ax3.xaxis.set_major_formatter(FuncFormatter(lambda x,pos: "-"+f'{x}'))
plt.tight_layout()
plt.savefig("figures/"+fn+"_long_slopes.pdf", dpi=300)
print("***********")

fig, (ax1, ax2, ax3) = plt.subplots(nrows=3, ncols=1, sharex=True, figsize=(4.5, 7))
#plt.hist(-fgk_slopes[:, 0, 0], color="#255628", bins=rbins, alpha=0.6, label="FGK", edgecolor='k')
ax1.hist(-f_slopes[:, 0, 0], color="#EBC333", bins=rbins, alpha=0.75, label="F", edgecolor='gray')
ax1.hist(-g_slopes[:, 0, 0], color="#217F83", bins=rbins, alpha=0.75, label="G", edgecolor='gray')
ax1.hist(-k_slopes[:, 0, 0], color="#8F0000", bins=rbins, alpha=0.75, label="K", edgecolor='gray')

ax1.legend(loc=1)
ax1.annotate("P=10-100 days", xy=(0.5, 0.8), xycoords='axes fraction')
ax1.set_yticks([])

#axd["B"].hist(-fgk_slopes[:, 1, 0], color="#255628", bins=rbins, alpha=0.6, label="FGK")
ax2.hist(-f_slopes[:, 1, 0], color="#EBC333", bins=rbins, alpha=0.75, label="F", edgecolor='gray')
ax2.hist(-g_slopes[:, 1, 0], color="#217F83", bins=rbins, alpha=0.75, label="G", edgecolor='gray')
ax2.hist(-k_slopes[:, 1, 0], color="#8F0000", bins=rbins, alpha=0.75, label="K", edgecolor='gray')

ax2.annotate("P=100-300 days", xy=(0.65, 0.8), xycoords='axes fraction')
ax2.set_yticks([])

#ax3.hist(-fgk_slopes[:, 2, 0], color="#255628", bins=rbins, alpha=0.6, label="FGK")
ax3.hist(-f_slopes[:, 2, 0], color="#EBC333", bins=rbins, alpha=0.75, label="F", edgecolor='gray')
ax3.hist(-g_slopes[:, 2, 0], color="#217F83", bins=rbins, alpha=0.75, label="G", edgecolor='gray')
ax3.hist(-k_slopes[:, 2, 0], color="#8F0000", bins=rbins, alpha=0.75, label="K", edgecolor='gray')
ax3.annotate("P=300-500 days", xy=(0.65, 0.8), xycoords='axes fraction')
ax3.set_yticks([])

ax3.set_xlabel("Cliff Slope", fontsize=12)
ax3.set_xscale('log')

ax3.invert_xaxis()
ax3.set_xticks([8e-2, 1e-2, 8e-4])
ax3.xaxis.set_major_formatter(FuncFormatter(lambda x,pos: "-"+f'{x}'))

plt.tight_layout()
#plt.savefig("figures/"+fn+"_slopes.pdf", dpi=300)

plt.show()