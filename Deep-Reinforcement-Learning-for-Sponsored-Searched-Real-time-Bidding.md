# Deep Reinforcement Learning for Sponsored Searched Real-time Bidding
> 논문: https://arxiv.org/abs/1803.00259  
> [Paper Collection of Real-Time Bidding](https://github.com/wnzhang/rtb-papers)

## Overview
* Dynamic environment 문제를 해결하는 reinforcement learning solution
1. How to handle environment changing problem?
    - 1시간 단위의 auction 데이터에 대한 **robust MDP model**를 고안
    - Impression 데이터를 **적절히 aggregation** (e.g. by hour)하며, 주기적인 (state transition에 대한) 패턴을 관찰
2. SS-RTB를 위한 **control-by-model framework**를 고안
    - Bid price를 직접 예측하기보다는, 해당 hour의 impression을 위한 bidding model을 만들고 real-time bidding을 한다.
    - 즉, real-time bidding model을 control하기 위한 optimal parameter policy를 학습
    > <-> control-by-action
3. Massive agent learning algorithm
    - Reward: competitive reward + cooperative reward

## Problem Definition
* Goal
  * Day d에 수입으로 들어오는 구매량 _PUR_AMT<sub>d</sub>_ 를 최대화, 비용 _COST<sub>d</sub>_ 를 최소화
  * constraint: _PUR_AMT<sub>d</sub>_ 는 advertiser의 기대치인 _g_ 보다 작아서는 안 된다.
* 식:
  * _max PUR_AMT<sub>d</sub> / COST<sub>d</sub>  s.t. PUR_AMT<sub>d</sub> >= g_
  * = _max PUR_AMT<sub>d</sub>  s.t. COST<sub>d</sub> >= c_

## Dataset
* Alibaba's search auction platform의 1000개의 큰 ads
  * 이틀치 (one day collection for train, the other day collection for test)
  * 하루에 1억(100 m) auctions

## Methodology
### Sketch model
* State _s_: _<b, t, auct>_
  * _b_: the budget left for the ad
    * not the budget preset by the advertiser
    * the cost that the ad expects to expend in the left steps of auctions
  * _t_: step number of sequence
  * _auct_: feature vector
* Action _a_
  * decision of generating the real-time bidding price for each auction
* Reward _r(s, a)_
  * The income (in terms of _PUR_AMT_) gained according to a specific action a under state s
* Episode _ep_
  * 1 day

### Robust MDP model

## Evaluation

### Offline
1. Single-agent
    * 만든 모델들끼리 비교
    * `PUR_AMT / COST`
2. Multi-agent

### Online
* Metrics
   * Key metric: `PUR_AMT / COST`
   * +: `CVR`, `ROI`, `PPC`
1. Single-agent
2. Multi-agent
3. Convergence
    * 150 m sample batch가 진행되고 나서야 converge -> DQN algorithm은 data expensive
    * Optimal policy를 찾기 위해서는 방대한 양의 데이터와 episode가 필요