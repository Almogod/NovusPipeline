# Reference deployments

One NovusPipeline server for one repository, behind TLS with rate and size limits:

- [`compose/`](compose): Docker Compose with nginx.
- [`kubernetes/`](kubernetes): kustomize manifests (Deployment, Service, Ingress, NetworkPolicy).

Read [docs/enterprise.md](../docs/enterprise.md), "Reference deployment" and "Monitoring",
before using them. Run one server per repository; never two on the same one.
