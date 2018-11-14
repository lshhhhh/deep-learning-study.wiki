https://cedar.buffalo.edu/~srihari/CSE574/Chap11/Ch11.3-MCMCSampling.pdf
#### 11.1 기본적인 표집 알고리즘
#### 11.2 마르코프 연쇄 몬테 카를로
#### 11.3 기브스 표집법
#### 11.4 조각 표집법
#### 11.5 하이브리드 몬테 카를로 알고리즘
#### 11.6 분할 함수 추정
## 11.1 기본적인 표집 알고리즘
https://lear.inrialpes.fr/~jegou/bishopreadinggroup/chap11.pdf

## 11.2 마르코프 연쇄 몬테 카를로 (MCMC)
* 마르코프 연쇄
  * 식 11.37
  * 정적 분포 Stationary distribution (with state diagram, transition matrix)
    * https://cdn-images-1.medium.com/max/1600/0*_Q1cCz6mt7OcXF9I.jpg
    * https://en.wikipedia.org/wiki/Markov_chain
* 몬테 카를로
  * https://terms.naver.com/entry.nhn?docId=5141760&cid=60266&categoryId=60266
* 마르코프 연쇄 몬테 카를로
  * 목표 분포를 근사
  * 마르코프 연쇄의 구성에 기반한 확률 분포로부터, 목표 분포의 stationary distribution를 구하고 sample을 추출하는 알고리즘
  * How to?
    1. 메트로폴리스 헤이스팅스 알고리즘
    2. 깁스 샘플링
### 11.2.2 메트로폴리스 헤이스팅스
  * 메트로폴리스 알고리즘
    * http://datum.io/tag/%EB%A9%94%ED%8A%B8%EB%A1%9C%ED%8F%B4%EB%A6%AC%EC%8A%A4-%EC%95%8C%EA%B3%A0%EB%A6%AC%EC%A6%98/
  * 메트로폴리스 헤이스팅스
    * http://enginius.tistory.com/514
    * Simulation
      * http://issactoast.com/118
    * variance of q?

## 11.3 기브스 표집법
* https://ratsgo.github.io/statistics/2017/05/31/gibbs/

## 11.4 조각 표집법
* ㅇㅋ

## 11.5 하이브리드 몬테 카를로 알고리즘
* MH보다 빠르게 converge
  * https://theclevermachine.wordpress.com/2012/11/18/mcmc-hamiltonian-monte-carlo-a-k-a-hybrid-monte-carlo/

## 11.6 분할 함수 추정
* 여태 우리는 z 무시했음 - 추정합시다

> 다양한 sampling 구현: http://www.di.fc.ul.pt/~jpn/r/PRML/chapter11.html