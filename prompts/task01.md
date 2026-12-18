I want to design a system to replace TensorBoard. I use pytorch and do experiments training vision models. TensorBoard is slow and flat. It decimates data. It does not allow organizing information effectively. It does not scale to having dozens of metrics. It does not support dynamic vizualizations without going through it's awful plugin system. Etc.

I want a system that is similar in some ways, but allows grouping runs into hierarchies. Allows capturing metrics at one rate, presenting them in another. Etc. We can just make things a lot better.

It should use a binary storage format. It's files' should be append. It must have efficient writes so we don't slow down training.

It should use rust for the server. Some nice reactive frontend. Native python bindings for aggregating metrics, images, and custom plugin binary data with a nice + efficient api for use during training.

The entire system is called "Trendmill". The frontend can connect to multiple backends (remote machines). And each backend can have multiple outer trainer base dirs loaded ("projects"). Each contains many training "runs", similar to tensorboard. It's just that we don't need several instances of the tensorboard server for different of our "projects". Instead that can be configured by a frontend.

Plots of scalar metrics and images are primary. I want a page, given a project, allows me to select which plots to see. I want to be able to toggle on/off runs and see them in the plots (like TensorBoard). Our metrics, like tensorboard, will be organized like "a/b/c". But our "panels" (groups of metrics into UI divs) should support multiple levels, not just one (Tensorboard would group "a/b/c/" with "a/y/z" because it ony looks at first slash).
