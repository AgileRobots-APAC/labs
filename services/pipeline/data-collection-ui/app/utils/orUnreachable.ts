import { data } from 'react-router'

// openapi-fetch rejects on a refused connection, which would otherwise render the route's error page
export default async function orUnreachable<T>(service: string, request: () => Promise<T>) {
  try {
    return await request()
  } catch (error) {
    console.error(`The ${service} service is unreachable`, error)
    return data({ message: `The ${service} service is unreachable` }, { status: 503 })
  }
}
