import arviz as az
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
#import pymc as pm
#import xarray as xr
import seaborn as sns
from scipy import stats as st
from scipy import special as sp


def sw_smooth(dat, x, y, lb = 0, ub = 1000, width = 100, sub=False, sub_col='participant', func = 'mean'):
    #dat should be pd dataframe
    #x should be PT
    #y usually accuracy but can be parameters
    # if sub==True: first smooth over each subject and then average over those
        # vincentizing
    
    #returns smoothed 
    
    if sub==True:

        for j in dat[sub_col].unique():
            dat_sub=dat[dat[sub_col]==j]
            sw_sub=np.array([])
            for i in range(lb,ub+1,1):
                lower = i - (width / 2) 
                upper = i + (width / 2)
                
                win = dat_sub.loc[(dat_sub[x]<= upper) & (dat_sub[x]>=lower)]
                
                sw_sub=np.append(sw_sub, win[y].mean())
            
            if j==dat[sub_col].unique()[0]:
                sw0=sw_sub
            else:
                sw0=np.column_stack((sw0,sw_sub))
        
        if func=='mean':
            sw=np.nanmean(sw0, axis=1)
        elif func=='sem':
            sw=np.nanstd(sw0, axis=1) / np.sqrt(len(dat[sub_col].unique()))
        else:
            return print('Specify mean or sem as a string for function to apply to sliding window')
                
                

            
    else:
        sw0=np.array([])
        for i in range(lb,ub+1,1):
            lower = i - (width / 2) 
            upper = i + (width / 2)
            
            win = dat.loc[(dat[x]<= upper) & (dat[x]>=lower)]
            
            if func=='mean':
                sw0=np.append(sw0, win[y].mean())
            elif func=='sem':
                sw0=np.append(sw0, win[y].sem())
            else:
                return print('Specify mean or sem as a string for function to apply to sliding window')
        sw=sw0
    
    return sw

def sw_smooth_sim(dat, width = 100, func = 'mean'):
    # smooth over predicted values
    # input is 2d array (number of timepoints are the rows and simmed values are columns)
        # smooths over these predictions
        # better for comparing to smoothed behavior
    # output is smoothed values
    sw=np.array([])
    sw_lo=np.array([])
    sw_hi=np.array([])
    for i in range(len(dat)):

        if 0 <= i - (width / 2):
            lower = i - (width / 2)
        else:
            lower = 0
        
        if len(dat) >= i + (width / 2):
            upper = i + (width / 2)
        else:
            upper = len(dat)
        
        win = dat[int(lower):int(upper),]

        if func=='mean':
            sw=np.append(sw, np.mean(win))
        elif func=='sem':
            sw=np.append(sw, np.std(win, ddof=1) / np.sqrt(np.size(win)))
        elif func=='sd':
            sw=np.append(sw, np.std(win, ddof=1))
        elif func=='CI':
            sw_lo=np.append(sw_lo, np.quantile(win, 0.025))
            sw_hi=np.append(sw_hi, np.quantile(win, 0.975))
        else:
            return print('Specify function as a string for function to apply to sliding window')
    
    if func=='CI':
        return sw_lo, sw_hi
    else:
        return sw


def sw_behav(dat, x='PT', y='accuracy', cond=[], values=[], lb=0, ub=1000, width=100, sub=False, sub_col='participant'):
    #runs sliding window on accuracy over time and returns dataframe for plotting different conditions
    #conditions are column names in df and values are the way they are split
    #   e.g. cond=['congr'], values=[0.5,-0.5]
    #   or for 2 cond: cond=['congr','age_group'] values=[[-0.5, 0.5], ['OA', 'YA']]
    
    plot_dict={}

    #if plotting raw timecourse
    if len(cond)==0:
        acc=sw_smooth(dat, x = x, y = y, lb=lb, ub=ub, width=width, sub=sub, sub_col=sub_col)
        acc_sem=sw_smooth(dat, x = x, y = y, lb=lb, ub=ub, width=width, sub=sub, sub_col=sub_col, func = 'sem')

        plot_dict['acc']=acc
        plot_dict['acc (sem)']=acc_sem
    
    #if comparing just congruency (or 1 condition)
    if len(cond)==1:
        for i in values:
            dat10=dat[dat[cond[0]]==i]
            acc=sw_smooth(dat10, x = x, y = y, lb=lb, ub=ub, width=width, sub=sub, sub_col=sub_col)
            acc_sem=sw_smooth(dat10, x = x, y = y, lb=lb, ub=ub, width=width, sub=sub, sub_col=sub_col, func = 'sem')
            
            label= cond[0] + "=" + str(i)
            label_sem=  cond[0] + "=" + str(i) + " (sem)"
            
            plot_dict[label]=acc
            plot_dict[label_sem]=acc_sem
    
    #if comparing 2 conditions (can extend to more but this was just for what i wanted to plot)
    if len(cond)==2:
        for i in values[0]:
            dat10=dat[dat[cond[0]]==i]
            for j in values[1]:
                dat1=dat10[dat10[cond[1]]==j]
                acc=sw_smooth(dat1, x = x, y = y, lb=lb, ub=ub, width=width, sub=sub, sub_col=sub_col)
                acc_sem=sw_smooth(dat1, x = x, y = y, lb=lb, ub=ub, width=width, sub=sub, sub_col=sub_col, func = 'sem')

                label = cond[0] + "=" + str(i) + " & " + cond[1] + "=" + str(j)
                label_sem = cond[0] + "=" + str(i) + " & " + cond[1] + "=" + str(j) + " (sem)"

                plot_dict[label]=acc
                plot_dict[label_sem]=acc_sem
    
    plot_dict['PT']=list(range(lb,ub+1))
    
    return pd.DataFrame(plot_dict)

def behav_plot(data, time='PT', 
            cond=['congr=0.5', 'congr=0.5 (sem)', 'congr=-0.5', 'congr=-0.5 (sem)'],
            color=['tab:blue', 'tab:orange'],
            labels=['congruent', 'incongruent'], band=True, alpha=1, ax=None):
    
    #plotting function for sliding window of behavior over time
    #takes pd dataframe from sw_con
    #time specifies time vector in df
    #cond specifies conditions as they are labeled in df
        # 
    #color specifies color for each label
    #labels are the number of conditions and label for each line

    ax=ax or plt.gca()
    
    for i in range(len(labels)):
        ax.plot(data[time], data[cond[2*i]], label=labels[i], color=color[i], alpha=alpha)
        if band==True:
            ax.plot(data[time], data[cond[2*i]]-data[cond[2*i+1]], color=color[i], alpha=0.1)
            ax.plot(data[time], data[cond[2*i]]+data[cond[2*i+1]], color=color[i], alpha=0.1)
            ax.fill_between(data[time], data[cond[2*i]]-data[cond[2*i+1]], 
                            data[cond[2*i]]+data[cond[2*i+1]], color=color[i], alpha=0.2)

    
    #ax.set_xlabel('PT')
    ax.set_ylabel('accuracy')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.legend(fontsize='x-small')
    
    return ax

def sim_plot(t, mean_sim, sd_sim, label, color, ax=None):
    # plot simmed smooth curve
    # from sw_smooth_sim

    ax=ax or plt.gca()

    ax.plot(t, mean_sim, label=label, color=color)
    ax.plot(t, mean_sim - sd_sim, color=color, alpha=0.1)
    ax.plot(t, mean_sim + sd_sim, color=color, alpha=0.1)
    ax.fill_between(t, mean_sim - sd_sim, mean_sim + sd_sim, color=color, alpha=0.2)

    return ax

def get_theta(fit, dat, pt_var_name='PT', acc_var_name='accuracy', cond_name=[]):
    #get mean theta for comparisons
        #eventually want to draw from each dist for theta - just test with means for now
        #estimate for theta on each trial which is nice - pm.Deterministic makes this possible
    
    #also matches theta with PT so it is prepped for sw smooth
    #included accuracy and congr as well just to make it easier

    summary_fit=az.summary(fit, var_names=['theta'])
    mean_theta=summary_fit['mean'].to_list()
    sd_theta=summary_fit['sd'].to_list()
    theta_lo=summary_fit['hdi_3%'].to_list()
    theta_hi=summary_fit['hdi_97%'].to_list()
    
    pt=dat[pt_var_name].to_list()
    acc=dat[acc_var_name].to_list()
    
    sum_dict={'PT':pt, 'accuracy':acc, 'mean_trial_theta':mean_theta, 
              'sd_trial_theta': sd_theta, 'theta_lo': theta_lo, 'theta_hi': theta_hi}
    if len(cond_name)>0:
        for i in cond_name:
            sum_dict[i]=dat[i].to_list()
    
    return pd.DataFrame(sum_dict) #returns pd dataframe ready to run through sw_smooth


def sw_compare(data, cond_name=[], cond_match=[], lb=0, ub=1000, width=100):
    # runs sw_smooth on theta estimates and accuracy
    # returns pd dataframe containing accuracy and predicted accuracy over time
    # cond_name is the column name to split data, cond_match is how to split
        # simple posterior predictive check
    # ready for plotting

    if len(cond_name)==0:
        theta_smooth=sw_smooth(data, x='PT', y='mean_trial_theta', lb=lb, ub=ub, width=width)
        theta_smooth_lo=sw_smooth(data, x='PT', y='theta_lo', lb=lb, ub=ub, width=width)
        theta_smooth_hi=sw_smooth(data, x='PT', y='theta_hi', lb=lb, ub=ub, width=width)
        
        acc_smooth=sw_smooth(data, x='PT', y='accuracy', lb=lb, ub=ub, width=width)
        acc_smooth_sem=sw_smooth(data, x='PT', y='accuracy', lb=lb, ub=ub, width=width, func='sem')
        
        plot_dict={'PT': [i for i in range(lb,ub+1)],
                    'obs': acc_smooth, 'obs (sem)':acc_smooth_sem,
                    'pred (by theta)': theta_smooth, 
                    'predicted (by theta) (lo)': theta_smooth_lo,
                   'pred (by theta) (hi)': theta_smooth_hi}
    else:
        plot_dict={'PT': [i for i in range(lb,ub+1)]}
        for i in cond_match:
            dat1=data[data[cond_name[0]]==i]

            label=cond_name[0] + '=' + str(i)

            acc_smooth=sw_smooth(dat1, x='PT', y='accuracy', lb=lb, ub=ub, width=width)
            acc_smooth_sem=sw_smooth(dat1, x='PT', y='accuracy', lb=lb, ub=ub, width=width, func='sem')

            plot_dict['obs,'+label]=acc_smooth
            plot_dict['obs,'+label+' (sem)']=acc_smooth_sem

        for j in cond_match:
            dat1=data[data[cond_name[0]]==j]

            label=cond_name[0] + '=' + str(j)
            
            theta_smooth=sw_smooth(dat1, x='PT', y='mean_trial_theta', lb=lb, ub=ub, width=width)
            theta_smooth_lo=sw_smooth(dat1, x='PT', y='theta_lo', lb=lb, ub=ub, width=width)
            theta_smooth_hi=sw_smooth(dat1, x='PT', y='theta_hi', lb=lb, ub=ub, width=width)

            plot_dict['pred,'+label+' (by theta)']=theta_smooth
            plot_dict['pred,'+label+' (by theta) (lo)']=theta_smooth_lo
            plot_dict['pred,'+label+' (by theta) (hi)']=theta_smooth_hi
        
    return pd.DataFrame(plot_dict)


def conflict_predict(alpha, beta, mu, sigma, b_habit, m_habit, s_habit, timepoint, congruency):
    #predict accuracy at a timepoint given parameters

    #create distributions
    g_dist = st.norm(loc = mu, scale = sigma)
    h_dist = st.norm(loc = m_habit, scale = s_habit)
    
    # calculate probabilities of being prepped
    p_g_prepped = g_dist.cdf(timepoint)
    p_h_prepped = h_dist.cdf(timepoint)
    p_both = p_g_prepped * p_h_prepped
    p_neither = (1-p_g_prepped) * (1-p_h_prepped)
    p_h_not_g = p_h_prepped * (1-p_g_prepped)
    p_g_not_h = p_g_prepped * (1-p_h_prepped)
    
    # calculate probabilities of being accurate
    # (As currently implemented, alpha for habit is ignored
    
    if (congruency == "congruent"):
        acc_neither = p_neither * alpha
        acc_h_not_g = (p_h_not_g * b_habit)
        acc_g_not_h = (p_g_not_h * beta)
        acc_both = (p_both * beta)
    elif (congruency == "incongruent"):
        acc_neither = p_neither * alpha
        acc_h_not_g = p_h_not_g * (1-b_habit)
        acc_g_not_h = (p_g_not_h * beta)
        acc_both = (p_both * beta)
    else:
        print("congruency is mis-specified. Returning zero accuracy")
        return 0

    total_prob_correct = acc_neither + acc_h_not_g + acc_g_not_h + acc_both

    return total_prob_correct

def ppc_plot(data, ax=None, time='PT', 
            cond_obs=['obs,congr', 'obs,congr (sem)', 'obs,incongr', 'obs,incongr (sem)'],
            cond_theta=['pred,congr (by mean trial theta)', 'pred,congr (by mean trial theta) (lo)',
                        'pred,congr (by mean trial theta) (hi)',
                        'pred,incongr (by mean trial theta)', 'pred,incongr (by mean trial theta) (lo)',
                        'pred,incongr (by mean trial theta) (hi)'],
            color=['tab:blue', 'tab:orange', 'tab:green', 'tab:red'],
            labels=['obs,congr', 'obs,incongr', 
                    'pred,congr (by mean trial theta)', 
                    'pred,incongr (by mean trial theta)']):
    
    #plotting function for posterior predictive with mean trial theta
    #takes pd dataframe from sw compare
    #time specifies time vector in df
    #cond specifies conditions as they are labeled in df
        # split into obs and theta since these will have different lengths (theta uses hi and lo)
        # !! these should be in the order of mean, variability measure .. mean, variability measure
        # different if including theta since we use credible intervals (theta=True)
            #there would then be two columns for theta variability instead of 1 like with acc (sem)
    #color specifies color for each label
    #labels are the number of conditions and label for each line

    ax=ax or plt.gca()
    #for plotting accuracy vs theta
    for i in range(int(len(cond_obs)/2)):
        ax.plot(data[time], data[cond_obs[2*i]], label=labels[i], color=color[i])
        ax.plot(data[time], data[cond_obs[2*i]]-data[cond_obs[2*i+1]], color=color[i], alpha=0.1)
        ax.plot(data[time], data[cond_obs[2*i]]+data[cond_obs[2*i+1]], color=color[i], alpha=0.1)
        ax.fill_between(data[time], data[cond_obs[2*i]]-data[cond_obs[2*i+1]], data[cond_obs[2*i]]+data[cond_obs[2*i+1]],
                        color=color[i],alpha=0.2)
        
    end_obs0=list(range(int(len(cond_obs)/2)))
    end_obs=end_obs0[-1]+1
    for j in range(int(len(cond_theta)/3)):
        ax.plot(data[time], data[cond_theta[3*j]], label=labels[end_obs+j], color=color[end_obs+j])
        ax.plot(data[time], data[cond_theta[3*j+1]], color=color[end_obs+j], alpha=0.1)
        ax.plot(data[time], data[cond_theta[3*j+2]], color=color[end_obs+j], alpha=0.1)
        ax.fill_between(data[time], data[cond_theta[3*j+1]], data[cond_theta[3*j+2]], color=color[end_obs+j], alpha=0.2)
    
    ax.set_xlabel('PT')
    ax.set_ylabel('accuracy')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.legend(fontsize='x-small')
    
    return ax

def get_dists(fit_YA, fit_OA):
    #for getting prep dists for habit and goal for two separate fits
    # used for aging data set comparison
    # can make this much more general
        
    sum_YA=az.summary(fit_YA, var_names=['mu_g_loc', 'sigma_g_loc', 'mu_h_loc', 'sigma_h_loc'])
    sum_OA=az.summary(fit_OA, var_names=['mu_g_loc', 'sigma_g_loc', 'mu_h_loc', 'sigma_h_loc'])
    
    YA_means=sum_YA['mean']
    OA_means=sum_OA['mean']
    
    YA_goal=np.random.normal(loc=inv_logit(YA_means['mu_g_loc']), 
                             scale=inv_logit(YA_means['sigma_g_loc']), size=10000)
    YA_habit=np.random.normal(loc=inv_logit(YA_means['mu_h_loc']), 
                             scale=inv_logit(YA_means['sigma_h_loc']), size=10000)
    OA_goal=np.random.normal(loc=inv_logit(OA_means['mu_g_loc']), 
                             scale=inv_logit(OA_means['sigma_g_loc']), size=10000)
    OA_habit=np.random.normal(loc=inv_logit(OA_means['mu_h_loc']), 
                             scale=inv_logit(OA_means['sigma_h_loc']), size=10000)
    
    plot_dict={'YA habit': YA_habit, 'YA goal': YA_goal,
              'OA habit': OA_habit, 'OA goal':OA_goal}
    
    return pd.DataFrame(plot_dict)

def par_compare(fit_YA, fit_OA):
    # used for just looking at mean parameter estimates across two models
    
    sum_YA=az.summary(fit_YA, var_names=['mu_g_loc', 'sigma_g_loc', 'mu_h_loc', 'sigma_h_loc',
                                        'beta_g_loc', 'beta_h_loc', 'alpha_loc'])
    sum_OA=az.summary(fit_OA, var_names=['mu_g_loc', 'sigma_g_loc', 'mu_h_loc', 'sigma_h_loc',
                                        'beta_g_loc', 'beta_h_loc', 'alpha_loc'])
    
    ya_inv=inv_logit(sum_YA['mean'])
    oa_inv=inv_logit(sum_OA['mean'])
    diff=np.subtract(ya_inv, oa_inv)
    
    d={"YA":ya_inv, "OA":oa_inv, "YA-OA":diff}
    df=pd.DataFrame(d)
    df.index=['mu_g_loc', 'sigma_g_loc', 'mu_h_loc', 'sigma_h_loc',
              'beta_g_loc', 'beta_h_loc', 'alpha_loc']
    
    return df

def inv_logit(p):
    #inverse logit function
    return np.exp(p) / (1 + np.exp(p))

def extract_means(fit, stat='mean'):
    #extract mean parameter estimates used for posterior predictive
    # should make this more general but works for now
    sum_fit = az.summary(fit, var_names=['mu_g_loc', 'mu_h_loc', 'sigma_g_loc', 'sigma_h_loc',
                                            'beta_g_loc', 'beta_h_loc','alpha_loc',
                                            'mu_g_scale', 'mu_h_scale', 'sigma_g_scale', 'sigma_h_scale',
                                            'beta_g_scale', 'beta_h_scale','alpha_scale'])
    return sum_fit[stat]

def sw_compare2(data, fit, lb=50, ub=700):
    # another method checking posteriors
    # predicts accuracy over time given parameter estimates

    #behavioral data
    dat1=data[data['congr']==0.5]
    dat2=data[data['congr']==-0.5]

    acc_smooth1=sw_smooth(dat1, x='PT', y='accuracy', lb=lb, ub=ub)
    acc_smooth2=sw_smooth(dat2, x='PT', y='accuracy', lb=lb, ub=ub)
    
    #model predictions
    means0=extract_means(fit)
    means=inv_logit(means0)
    congr=[]
    incon=[]
    for i in range(lb, ub+1):
        congr_prob=conflict_predict(alpha=means['alpha_loc'], beta=means['beta_g_loc'], mu=means['mu_g_loc']*1000, 
                                    sigma=means['sigma_g_loc']*1000,b_habit=means['beta_h_loc'], 
                                    m_habit=means['mu_h_loc']*1000,
                                    s_habit=means['sigma_h_loc']*1000, timepoint=i, congruency='congruent')
        congr.append(congr_prob)
        
        incongr_prob=conflict_predict(alpha=means['alpha_loc'], beta=means['beta_g_loc'], mu=means['mu_g_loc']*1000, 
                                    sigma=means['sigma_g_loc']*1000,b_habit=means['beta_h_loc'], 
                                    m_habit=means['mu_h_loc']*1000,
                                    s_habit=means['sigma_h_loc']*1000, timepoint=i, congruency='incongruent')
        incon.append(incongr_prob)

    plot_dict={'time': list(range(lb,ub+1)), 'obs,congr': acc_smooth1, 'obs,incongr': acc_smooth2,
               'pred,congr (by parameter means)': congr,
               'pred,incongr (by parameter means)': incon}
    
    return pd.DataFrame(plot_dict) #returns pd dataframe ready for plotting


def prior_pred_plot(behav_dat, mu_g, sigma_g, beta_g, mu_h, sigma_h, beta_h, alpha, 
                    lb, ub, color=['tab:blue', 'tab:orange', 'tab:green', 'tab:red'], ax=None):
    #takes in behavioral data (from sw_con) parameter values, simulates data, and compares this to behavior
    
    congr=[]
    incongr=[]
    for i in range(lb, ub+1):
        congr_prob=conflict_predict(alpha=alpha, beta=beta_g, mu=mu_g, sigma=sigma_g, b_habit=beta_h,
                                    m_habit=mu_h, s_habit=sigma_h, timepoint=i, congruency='congruent')
        congr.append(congr_prob)
        
        incongr_prob=conflict_predict(alpha=alpha, beta=beta_g, mu=mu_g, sigma=sigma_g, b_habit=beta_h,
                                    m_habit=mu_h, s_habit=sigma_h, timepoint=i, congruency='incongruent')
        incongr.append(incongr_prob)
    
    cols=behav_dat.columns
    cond_obs=cols.to_list()
    
    time=[i for i in range(lb, ub+1)]
    num_obs=int(len(cond_obs)/2)
    
    ax=ax or plt.gca()
    #plot behavior
    for i in range(int(len(cond_obs)/2)):
        ax.plot(time, behav_dat[cond_obs[2*i]], label=cond_obs[2*i], color=color[i])
        ax.plot(time, behav_dat[cond_obs[2*i]]-behav_dat[cond_obs[2*i+1]], color=color[i], alpha=0.1)
        ax.plot(time, behav_dat[cond_obs[2*i]]+behav_dat[cond_obs[2*i+1]], color=color[i], alpha=0.1)
        ax.fill_between(time, behav_dat[cond_obs[2*i]]-behav_dat[cond_obs[2*i+1]], 
                        behav_dat[cond_obs[2*i]]+behav_dat[cond_obs[2*i+1]], alpha=0.2)
    
    #plot predictions
    ax.plot(time, congr, label='congr, sim', color=color[num_obs])
    ax.plot(time, incongr, label='incongr, sim', color=color[num_obs+1])
    
    ax.set_xlabel('PT')
    ax.set_ylabel('accuracy')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.legend(fontsize='x-small')
    
    return ax #returns plot of pred vs obs

def post_pred_sim2(fit, t, x, n, mu_diff=True, sigma_diff=True, beta_diff=True, par=''):
    #sim based off of parameter esimates
    #randomly picks n values from all draws and sims n curves
    #t is time vector
    #x is covariate value (scalar)
    #n is number of sims

    post=fit.posterior

    if mu_diff==False:
        mu_g0 = inv_logit(post['mu_g_loc'])
        mu_h0 = inv_logit(post['mu_h_loc'])
    else:
        mu_g0 = inv_logit(post['mu_g_loc'] + post['delta_mu_g_loc' + str(par)]*x)
        mu_h0 = inv_logit(post['mu_h_loc'] + post['delta_mu_h_loc' + str(par)]*x)
    if sigma_diff==False:
        sigma_g0 = inv_logit(post['sigma_g_loc'])
        sigma_h0 = inv_logit(post['sigma_h_loc'])
    else:
        sigma_g0 = inv_logit(post['sigma_g_loc'] + post['delta_sigma_g_loc' + str(par)]*x)
        sigma_h0 = inv_logit(post['sigma_h_loc'] + post['delta_sigma_h_loc' + str(par)]*x)
    if beta_diff==False:
        beta_g0 = inv_logit(post['beta_g_loc'])
        beta_h0 = inv_logit(post['beta_h_loc'])
    else:
        beta_g0 = inv_logit(post['beta_g_loc'] + post['delta_beta_g_loc' + str(par)]*x)
        beta_h0 = inv_logit(post['beta_h_loc'] + post['delta_beta_h_loc' + str(par)]*x)
    alpha0 = inv_logit(post['alpha_loc'])
    
    for i in range(0,n):
        chain=np.random.randint(0, len(mu_g0))
        draw=np.random.randint(0, len(mu_g0[0]))

        post_i0, post_c0 = rpm2_pred(t, 
                                    mu_g=mu_g0[chain][draw].values, 
                                    sigma_g=sigma_g0[chain][draw].values,
                                    mu_h=mu_h0[chain][draw].values,
                                    sigma_h=sigma_h0[chain][draw].values,
                                    beta_g=beta_g0[chain][draw].values,
                                    beta_h=beta_h0[chain][draw].values, 
                                    alpha=alpha0[chain][draw].values
                                    )
        
        if i==0:
            post_i=post_i0
            post_c=post_c0
        else:
            post_i=np.column_stack((post_i, post_i0))
            post_c=np.column_stack((post_c, post_c0))

    return post_i, post_c

def get_diff(fit, par, val=0.5):
    #for getting difference in pars affected by covariates
    post=fit.posterior
    
    lo=inv_logit(post[par + '_loc'] + post['delta_'+par+'_loc']*(-1*val))
    hi=inv_logit(post[par + '_loc'] + post['delta_'+par+'_loc']*val)
    
    return hi-lo

def plot_diff(diff, title, binwidth=0.005, ax=None):
    #for plotting difference in pars
    return sns.histplot(diff.median(('chain')), binwidth=binwidth, ax=ax).set(title=title) 

def get_dist_cred(x, fit, cred_int=0.95, step=0.01, time_2=True):
    # representing credible intervals in response prep distributions
    # my best guess was to try to estimate upper/lower densities with all combinations of mu/sigma
    # try to represent all possibilities in the 95% credible interval for what the response prep dist would look like
        # pretty conservative i think
    
    post=fit.posterior

    if time_2==True:
        mu_lo=2*inv_logit(post['mu_loc'] + post['delta_mu_loc']*-0.5)
        mu_hi=2*inv_logit(post['mu_loc'] + post['delta_mu_loc']*0.5)
        sigma_lo=2*inv_logit(post['sigma_loc'] + post['delta_sigma_loc']*-0.5)
        sigma_hi=2*inv_logit(post['sigma_loc'] + post['delta_sigma_loc']*0.5)
    else:
        mu_lo=inv_logit(post['mu_loc'] + post['delta_mu_loc']*-0.5)
        mu_hi=inv_logit(post['mu_loc'] + post['delta_mu_loc']*0.5)
        sigma_lo=inv_logit(post['sigma_loc'] + post['delta_sigma_loc']*-0.5)
        sigma_hi=inv_logit(post['sigma_loc'] + post['delta_sigma_loc']*0.5)
    
    start=0.5-(0.95/2)
    end=0.5+(0.95/2)
    for i in np.arange(start, end+step, step):
        for j in np.arange(start, end+step, step):
            y_lo01=st.norm.pdf(x, mu_lo.quantile(i, dim=['chain','draw']), sigma_lo.quantile(j, dim=['chain','draw']))
            y_hi01=st.norm.pdf(x, mu_hi.quantile(i, dim=['chain','draw']), sigma_hi.quantile(j, dim=['chain','draw']))
            
            if i==start and j==start:
                y_lo=np.array(y_lo01)
                y_hi=np.array(y_hi01)
            else:
                y_lo=np.column_stack((y_lo,y_lo01))
                y_hi=np.column_stack((y_hi,y_hi01))
                
    
    y_lo_min=[];y_lo_max=[];y_hi_min=[];y_hi_max=[]
    for i in range(len(x)):
        y_lo_min.append(min(y_lo[i,:]))
        y_lo_max.append(max(y_lo[i,:]))
        y_hi_min.append(min(y_hi[i,:]))
        y_hi_max.append(max(y_hi[i,:]))
        
    return y_lo_min,y_lo_max,y_hi_min,y_hi_max 

def plot_dist_diff(x, fit, ax=None, cred_int=0.95, step=0.05, time_2=True):
    #for plotting difference in response prep dists affected by covariates
    post=fit.posterior
    
    if time_2==True:
        mu_lo=2*inv_logit(post['mu_loc'] + post['delta_mu_loc']*-0.5)
        mu_hi=2*inv_logit(post['mu_loc'] + post['delta_mu_loc']*0.5)
        sigma_lo=2*inv_logit(post['sigma_loc'] + post['delta_sigma_loc']*-0.5)
        sigma_hi=2*inv_logit(post['sigma_loc'] + post['delta_sigma_loc']*0.5)
    else:
        mu_lo=inv_logit(post['mu_loc'] + post['delta_mu_loc']*-0.5)
        mu_hi=inv_logit(post['mu_loc'] + post['delta_mu_loc']*0.5)
        sigma_lo=inv_logit(post['sigma_loc'] + post['delta_sigma_loc']*-0.5)
        sigma_hi=inv_logit(post['sigma_loc'] + post['delta_sigma_loc']*0.5)
    
    y_lo=st.norm.pdf(x, mu_lo.median(('chain','draw')), sigma_lo.median(('chain','draw')))
    y_hi=st.norm.pdf(x, mu_hi.median(('chain','draw')), sigma_hi.median(('chain','draw')))
    
    y_lo_min,y_lo_max,y_hi_min,y_hi_max = get_dist_cred(x, fit, cred_int=cred_int, step=step, time_2=time_2)
    
    ax=ax or plt.gca()
    
    ax.plot(x*1000, y_lo, color='tab:blue', label='after correct')
    ax.plot(x*1000, y_lo_min, color='tab:blue', alpha=0.1)
    ax.plot(x*1000, y_lo_max, color='tab:blue', alpha=0.1)
    ax.fill_between(x*1000, y_lo_min, y_lo_max, color='tab:blue', alpha=0.1)
    ax.plot(x*1000, y_hi, color='tab:orange', label='after error')
    ax.plot(x*1000, y_hi_min, color='tab:orange', alpha=0.1)
    ax.plot(x*1000, y_hi_max, color='tab:orange', alpha=0.1)
    ax.fill_between(x*1000, y_hi_min, y_hi_max, color='tab:orange', alpha=0.1)
    ax.set_xlabel('time')
    ax.set_ylabel('density')
    ax.legend(fontsize='small')
    
    return ax

## example of how to plot:
    #x=np.arange(0,1.1,0.001)
    #fig,ax=plt.subplots()
    #plot_dist_diff(x, fit2, ax=ax, cred_int=0.95, step=0.05, time_2=True)
    #plt.show()

def emg_cdf(x, mu, sigma, lam):
    # function to get ex gaussian cdf
    # x is a number or vector
    # mu is mean of normal component, sigma is sd of normal component
    # lam is rate of exponential component

    a=st.norm.cdf(x, loc=mu, scale=sigma)
    b= (1/2) * np.exp((lam / 2) * (2*mu + lam*sigma**2 - 2*x))
    c=sp.erfc((mu + lam*sigma**2 - x)/(2**(1/2) * sigma))

    return a - b*c

def lam2K(lam, sigma):
    # converts lambda to K for ex gaussian parameterizations
    return 1 / (lam * sigma)

#function to get summary stat for posterior prediction
def get_stat(fit, stat='median', pars=['mu', 'sigma', 'beta', 'alpha']):
    summary=az.summary(fit, var_names=pars, stat_focus=stat)
    return summary[stat]


### different prediction functions ###
def rpm1_pred(t, mu, sigma, beta, alpha):
    #function to predict rpm curve for normal dist with beta
    phi=st.norm.cdf(t, loc=mu, scale=sigma) #Pr(prep|time)
    not_phi = 1 - phi #Pr(not prep|time)
    
    psi1 = not_phi*alpha #Pr(correct|not prepped)
    psi2 = phi*beta #Pr(correct|prepped)
    
    theta = psi1 + psi2
    return theta

def rpm1_emg1_pred(t, mu, sigma, lam, beta, alpha):
    #function to predict rpm curve for emg dist with beta
    phi=emg_cdf(t, mu, sigma, lam) #Pr(prep|time)
    not_phi = 1 - phi #Pr(not prep|time)
    
    psi1 = not_phi*alpha #Pr(correct|not prepped)
    psi2 = phi*beta #Pr(correct|prepped)
    
    theta = psi1 + psi2
    return theta

def rpm1_emg2_pred(t, mu, sigma, lam, alpha):
    #function to predict rpm curve for emg dist with no beta (beta=1)
    phi=emg_cdf(t, mu, sigma, lam) #Pr(prep|time)
    not_phi = 1 - phi #Pr(not prep|time)
    
    psi1 = not_phi*alpha #Pr(correct|not prepped)
    psi2 = phi #Pr(correct|prepped)
    
    theta = psi1 + psi2
    return theta

def rpm2_pred(t, mu_g, mu_h, sigma_g, sigma_h, beta_g, beta_h, alpha):
    # predicted accuracy given parameters for conflict model
    # returns both incongruent and congruent
    phi_g=st.norm.cdf(t, loc=mu_g, scale=sigma_g) #Pr(prep g|time)
    phi_h=st.norm.cdf(t, loc=mu_h, scale=sigma_h) #Pr(prep h|time)
    not_phi_g = 1 - phi_g #Pr(not prep|time)
    not_phi_h = 1 - phi_h #Pr(not prep|time)
    
    psi1 = not_phi_g*not_phi_h*alpha #Pr(correct|h and g not prepped)
    psi2_incon = not_phi_g*phi_h*(1-beta_h)
    psi2_congr = not_phi_g*phi_h*beta_h #Pr(correct|h prep, g not prep)
    psi3 = phi_g*not_phi_h*beta_g #Pr(correct|h not prep, g prep)
    psi4 = phi_g*phi_h*beta_g #Pr(correct| h and g prep)
    
    theta_incon = psi1 + psi2_incon + psi3 + psi4
    theta_congr = psi1 + psi2_congr + psi3 + psi4

    return theta_incon,theta_congr

def rpm2_emg2_pred(t, mu_g, mu_h, sigma_g, sigma_h, lam_g, lam_h, alpha):
    # predicted accuracy given parameters for conflict model (underlying emg dist)
    # returns both incongruent and congruent
    phi_g=emg_cdf(t, mu_g, sigma_g, lam_g) #Pr(prep g|time)
    phi_h=emg_cdf(t, mu_h, sigma_h, lam_h) #Pr(prep h|time)
    not_phi_g = 1 - phi_g #Pr(not prep|time)
    not_phi_h = 1 - phi_h #Pr(not prep|time)
    
    psi1 = not_phi_g*not_phi_h*alpha #Pr(correct|h and g not prepped)
    psi2_incon = 0 #not_phi_g*phi_h*(1-beta_h) 
    psi2_congr = not_phi_g*phi_h #Pr(correct|h prep, g not prep)
    psi3 = phi_g*not_phi_h #Pr(correct|h not prep, g prep)
    psi4 = phi_g*phi_h #Pr(correct| h and g prep)
    
    theta_incon = psi1 + psi2_incon + psi3 +psi4
    theta_congr = psi1 + psi2_congr + psi3 +psi4

    return theta_incon,theta_congr



